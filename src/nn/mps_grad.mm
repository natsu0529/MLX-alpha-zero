#include "nn/mps_grad.h"

#include "nn/train.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdlib>
#include <stdexcept>

namespace maz {

struct MpsGrad::Impl {
  id<MTLCommandQueue> queue = nil;
  MPSGraphDevice* device = nil;
  MPSGraph* graph = nil;
  NetConfig config;
  MPSGraphTensor *obs = nil, *policy = nil, *z = nil, *policy_coef = nil, *value_coef = nil, *scale = nil;
  std::vector<std::string> names;             // trainable parameters, in placeholder order
  NSMutableArray<MPSGraphTensor*>* params = nil;
  NSMutableArray<MPSGraphTensor*>* targets = nil;  // loss, one gradient per parameter, then statistics
  std::vector<std::string> norms;             // BatchNorm layers: targets hold (mean, variance) for each
};

namespace {

using Tensor = MPSGraphTensor*;

NSArray<NSNumber*>* ns_shape(const mx::Shape& shape) {
  NSMutableArray<NSNumber*>* out = [NSMutableArray array];
  for (int d : shape) [out addObject:@(d)];
  return out;
}

// Builds the training-mode forward pass. Parameters are float32 placeholders in MLX's
// layouts; activations are `type`.
struct Builder {
  MPSGraph* g;
  MPSDataType type;
  MpsGrad::Impl& impl;
  const Params& shapes;  // the network's parameters, for their shapes

  Tensor param(const std::string& name) {
    Tensor p = [g placeholderWithShape:ns_shape(shapes.at(name).shape()) dataType:MPSDataTypeFloat32 name:nil];
    impl.names.push_back(name);
    [impl.params addObject:p];
    return p;
  }
  Tensor cast(Tensor x) { return type == MPSDataTypeFloat32 ? x : [g castTensor:x toType:type name:nil]; }
  Tensor to32(Tensor x) {
    return type == MPSDataTypeFloat32 ? x : [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
  }

  Tensor conv(const std::string& name, Tensor x) {
    // MLX weights are (out, kh, kw, in); MPSGraph's HWIO is (kh, kw, in, out).
    Tensor w = [g transposeTensor:param(name + ".weight") permutation:@[@1, @2, @3, @0] name:nil];
    MPSGraphConvolution2DOpDescriptor* d =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                         strideInY:1
                                                   dilationRateInX:1
                                                   dilationRateInY:1
                                                            groups:1
                                                      paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                        dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                     weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    return [g convolution2DWithSourceTensor:x weightsTensor:cast(w) descriptor:d name:nil];
  }

  // BatchNorm over (B, H, W) with the batch's statistics, which are computed in float32.
  Tensor norm(const std::string& name, Tensor x) {
    NSArray<NSNumber*>* axes = @[@0, @1, @2];
    Tensor x32 = to32(x);
    Tensor mean = [g meanOfTensor:x32 axes:axes name:nil];
    Tensor centered = [g subtractionWithPrimaryTensor:x32 secondaryTensor:mean name:nil];
    Tensor var = [g meanOfTensor:[g squareWithTensor:centered name:nil] axes:axes name:nil];
    Tensor eps = [g constantWithScalar:nn::kBatchNormEps dataType:MPSDataTypeFloat32];
    Tensor inv = [g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:var secondaryTensor:eps name:nil]
                                           name:nil];
    Tensor gain = [g multiplicationWithPrimaryTensor:inv secondaryTensor:param(name + ".weight") name:nil];
    Tensor bias = param(name + ".bias");
    impl.norms.push_back(name);
    [stats addObject:mean];
    [stats addObject:var];
    // The whole normalization runs in float32, so that its backward sums over every
    // position (the gradients of gain, bias and the statistics) keep their digits: with
    // them in float16, 6,000 pretraining steps ended 0.04 nats worse in policy loss.
    Tensor y = [g multiplicationWithPrimaryTensor:centered secondaryTensor:gain name:nil];
    return cast([g additionWithPrimaryTensor:y secondaryTensor:bias name:nil]);
  }

  Tensor linear(const std::string& name, Tensor x) {
    Tensor w = [g transposeTensor:param(name + ".weight") permutation:@[@1, @0] name:nil];
    Tensor y = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:cast(w) name:nil];
    return [g additionWithPrimaryTensor:y secondaryTensor:cast(param(name + ".bias")) name:nil];
  }

  Tensor relu(Tensor x) { return [g reLUWithTensor:x name:nil]; }

  NSMutableArray<MPSGraphTensor*>* stats = [NSMutableArray array];
};

std::vector<float> host(const mx::array& a) {
  auto f = mx::contiguous(mx::astype(a, mx::float32));
  f.eval();
  return std::vector<float>(f.data<float>(), f.data<float>() + f.size());
}

MPSGraphTensorData* feed(MPSGraphDevice* device, const mx::array& value) {
  auto f = mx::contiguous(mx::astype(value, mx::float32));
  f.eval();
  NSData* data = [NSData dataWithBytes:f.data<float>() length:f.size() * sizeof(float)];
  mx::Shape shape = f.shape();
  if (shape.empty()) shape.push_back(1);
  return [[MPSGraphTensorData alloc] initWithDevice:device data:data shape:ns_shape(shape) dataType:MPSDataTypeFloat32];
}

MPSGraphTensorData* feed(MPSGraphDevice* device, const std::vector<float>& values) {
  NSData* data = [NSData dataWithBytes:values.data() length:values.size() * sizeof(float)];
  return [[MPSGraphTensorData alloc] initWithDevice:device
                                               data:data
                                              shape:@[@(values.size())]
                                           dataType:MPSDataTypeFloat32];
}

mx::array read(MPSGraphTensorData* data, const mx::Shape& shape) {
  size_t count = 1;
  for (int d : shape) count *= d;
  void* buffer = std::malloc(sizeof(float) * count);
  if (!buffer) throw std::bad_alloc();
  [[data mpsndarray] readBytes:buffer strideBytes:nil];
  return mx::array(buffer, shape, mx::float32, [](void* p) { std::free(p); });
}

// Per-sample coefficients of a weighted mean: w / max(sum(w), 1), or 1 / B without weights.
std::vector<float> coefficients(const std::optional<mx::array>& weight, int batch) {
  if (!weight) return std::vector<float>(batch, 1.0f / batch);
  auto w = host(*weight);
  double sum = 0;
  for (float v : w) sum += v;
  float norm = static_cast<float>(std::max(sum, 1.0));
  for (auto& v : w) v /= norm;
  return w;
}

}  // namespace

MpsGrad::MpsGrad(const NetConfig& config, bool half) : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) throw std::runtime_error("no Metal device for MPSGraph");
    impl_->queue = [device newCommandQueue];
    impl_->device = [MPSGraphDevice deviceWithMTLDevice:device];
    impl_->config = config;
    impl_->params = [NSMutableArray array];
    AlphaZeroNet shapes(config);
    auto [height, width, planes] = config.observation_shape;
    MPSGraph* g = [MPSGraph new];
    MPSDataType type = half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    Builder b{g, type, *impl_, shapes.params};

    impl_->obs = [g placeholderWithShape:@[@-1, @(height), @(width), @(planes)] dataType:MPSDataTypeFloat32 name:nil];
    impl_->policy = [g placeholderWithShape:@[@-1, @(config.num_actions)] dataType:MPSDataTypeFloat32 name:nil];
    impl_->z = [g placeholderWithShape:@[@-1] dataType:MPSDataTypeFloat32 name:nil];
    impl_->policy_coef = [g placeholderWithShape:@[@-1] dataType:MPSDataTypeFloat32 name:nil];
    impl_->value_coef = [g placeholderWithShape:@[@-1] dataType:MPSDataTypeFloat32 name:nil];
    impl_->scale = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];

    Tensor x = b.relu(b.norm("stem_norm", b.conv("stem", b.cast(impl_->obs))));
    for (int i = 0; i < config.blocks; ++i) {
      auto block = "blocks." + std::to_string(i);
      Tensor y = b.relu(b.norm(block + ".norm1", b.conv(block + ".conv1", x)));
      y = b.norm(block + ".norm2", b.conv(block + ".conv2", y));
      x = b.relu([g additionWithPrimaryTensor:x secondaryTensor:y name:nil]);
    }
    Tensor pol = b.relu(b.norm("policy_norm", b.conv("policy_conv", x)));
    pol = [g reshapeTensor:pol withShape:@[@-1, @(2 * height * width)] name:nil];
    Tensor logits = b.to32(b.linear("policy_out", pol));
    Tensor v = b.relu(b.norm("value_norm", b.conv("value_conv", x)));
    v = [g reshapeTensor:v withShape:@[@-1, @(height * width)] name:nil];
    v = b.relu(b.linear("value_hidden", v));
    v = [g tanhWithTensor:b.to32(b.linear("value_out", v)) name:nil];
    v = [g reshapeTensor:v withShape:@[@-1] name:nil];

    // loss = sum(policy_coef * cross entropy) + sum(value_coef * squared error), in float32.
    // MPSGraph has no gradient for a maximum reduction, so the cross entropy comes from
    // its own operation rather than from a hand-written log-sum-exp.
    Tensor cross = [g softMaxCrossEntropyWithSourceTensor:logits
                                             labelsTensor:impl_->policy
                                                     axis:1
                                            reductionType:MPSGraphLossReductionTypeNone
                                                     name:nil];
    if (cross.shape.count > 1) cross = [g reductionSumWithTensor:cross axes:@[@1] name:nil];
    cross = [g reshapeTensor:cross withShape:@[@-1] name:nil];
    Tensor squared = [g squareWithTensor:[g subtractionWithPrimaryTensor:v secondaryTensor:impl_->z name:nil] name:nil];
    Tensor per_sample =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cross secondaryTensor:impl_->policy_coef name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:squared secondaryTensor:impl_->value_coef name:nil]
                                name:nil];
    Tensor loss = [g reductionSumWithTensor:per_sample axes:@[@0] name:nil];
    Tensor scaled = [g multiplicationWithPrimaryTensor:loss secondaryTensor:impl_->scale name:nil];
    NSDictionary<MPSGraphTensor*, MPSGraphTensor*>* grads = [g gradientForPrimaryTensor:scaled
                                                                           withTensors:impl_->params
                                                                                  name:nil];
    impl_->targets = [NSMutableArray arrayWithObject:loss];
    for (MPSGraphTensor* p in impl_->params)
      [impl_->targets addObject:[g divisionWithPrimaryTensor:grads[p] secondaryTensor:impl_->scale name:nil]];
    [impl_->targets addObjectsFromArray:b.stats];
    impl_->graph = g;
  }
}

MpsGrad::~MpsGrad() = default;

std::pair<mx::array, Params> MpsGrad::operator()(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                                 const mx::array& z, const std::optional<mx::array>& policy_weight,
                                                 const std::optional<mx::array>& value_weight) {
  int batch = obs.shape(0);
  auto [height, width, planes] = impl_->config.observation_shape;
  Params grads;
  mx::array loss = mx::array(0.0f);
  @autoreleasepool {
    MPSGraphDevice* device = impl_->device;
    NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds = [NSMutableDictionary dictionary];
    feeds[impl_->obs] = feed(device, obs);
    feeds[impl_->policy] = feed(device, policy);
    feeds[impl_->z] = feed(device, z);
    feeds[impl_->policy_coef] = feed(device, coefficients(policy_weight, batch));
    feeds[impl_->value_coef] = feed(device, coefficients(value_weight, batch));
    // Backpropagating batch * loss keeps float16 activation gradients away from underflow;
    // it is exact in float32 as well, so both precisions use it.
    feeds[impl_->scale] = feed(device, std::vector<float>{static_cast<float>(batch)});
    for (size_t i = 0; i < impl_->names.size(); ++i)
      feeds[impl_->params[i]] = feed(device, net.params.at(impl_->names[i]));
    NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* out = [impl_->graph runWithMTLCommandQueue:impl_->queue
                                                                                           feeds:feeds
                                                                                   targetTensors:impl_->targets
                                                                                targetOperations:nil];
    loss = mx::reshape(read(out[impl_->targets[0]], {1}), {});
    for (size_t i = 0; i < impl_->names.size(); ++i)
      grads.insert_or_assign(impl_->names[i],
                             read(out[impl_->targets[1 + i]], net.params.at(impl_->names[i]).shape()));
    // Running statistics, as nn::batch_norm: the unbiased variance, momentum 0.1.
    size_t first = 1 + impl_->names.size();
    auto keep = mx::array(static_cast<float>(1 - nn::kBatchNormMomentum));
    auto take = mx::array(static_cast<float>(nn::kBatchNormMomentum));
    for (size_t i = 0; i < impl_->norms.size(); ++i) {
      const auto& name = impl_->norms[i];
      int features = net.params.at(name + ".weight").shape(0);
      double n = static_cast<double>(batch) * height * width;
      auto mean = mx::reshape(read(out[impl_->targets[first + 2 * i]], {features}), {features});
      auto var = mx::multiply(read(out[impl_->targets[first + 2 * i + 1]], {features}),
                              mx::array(static_cast<float>(n / (n - 1))));
      net.params.insert_or_assign(
          name + ".running_mean",
          mx::add(mx::multiply(keep, net.params.at(name + ".running_mean")), mx::multiply(take, mean)));
      net.params.insert_or_assign(
          name + ".running_var",
          mx::add(mx::multiply(keep, net.params.at(name + ".running_var")), mx::multiply(take, var)));
    }
  }
  (void)planes;
  return {loss, grads};
}

Gradients::Gradients(const NetConfig& config, const std::string& backend) : backend_(backend) {
  if (backend_ == "auto") backend_ = mx::metal::is_available() && MTLCreateSystemDefaultDevice() != nil ? "mps16" : "mlx";
  if (backend_ == "mps16" || backend_ == "mps32")
    mps_ = std::make_unique<MpsGrad>(config, backend_ == "mps16");
  else if (backend_ != "mlx")
    throw std::invalid_argument("unknown gradients backend " + backend_ + " (auto, mlx, mps32 or mps16)");
}

Gradients::~Gradients() = default;

std::pair<mx::array, Params> Gradients::operator()(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                                   const mx::array& z, const std::optional<mx::array>& policy_weight,
                                                   const std::optional<mx::array>& value_weight) {
  if (mps_) return (*mps_)(net, obs, policy, z, policy_weight, value_weight);
  return loss_and_grad(net, obs, policy, z, policy_weight, value_weight);
}

float train_step(AlphaZeroNet& net, AdamW& optimizer, Gradients& gradients, const mx::array& obs,
                 const mx::array& policy, const mx::array& z, const std::optional<mx::array>& policy_weight,
                 const std::optional<mx::array>& value_weight) {
  auto [loss, grads] = gradients(net, obs, policy, z, policy_weight, value_weight);
  optimizer.update(net, grads);
  auto arrays = net.arrays();
  auto state = optimizer.arrays();
  arrays.insert(arrays.end(), state.begin(), state.end());
  mx::eval(arrays);
  return loss.item<float>();
}

}  // namespace maz
