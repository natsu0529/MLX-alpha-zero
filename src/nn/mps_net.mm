#include "nn/mps_net.h"

#include "core/profile.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdlib>
#include <stdexcept>

namespace maz {

struct MpsNet::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  MPSGraphDevice* graph_device = nil;
  MPSGraph* graph = nil;
  MPSGraphTensor* input = nil;
  MPSGraphTensor* priors = nil;
  MPSGraphTensor* values = nil;
  std::array<int, 3> observation_shape{};
  int num_actions = 0;
};

namespace {

// A float32 constant from an MLX array, cast to the graph's precision.
MPSGraphTensor* constant(MPSGraph* graph, const mx::array& value, MPSDataType type) {
  auto host = mx::contiguous(mx::astype(value, mx::float32));
  host.eval();
  NSData* data = [NSData dataWithBytes:host.data<float>() length:host.size() * sizeof(float)];
  NSMutableArray<NSNumber*>* shape = [NSMutableArray array];
  for (int d : host.shape()) [shape addObject:@(d)];
  MPSGraphTensor* tensor = [graph constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
  return type == MPSDataTypeFloat32 ? tensor : [graph castTensor:tensor toType:type name:nil];
}

// Convolution `name` followed by BatchNorm `norm` in eval mode, as one convolution with a
// bias: w' = w * s and b' = beta - mean * s, with s = gamma / sqrt(var + eps).
MPSGraphTensor* conv_norm(MPSGraph* graph, const Params& p, const std::string& name,
                          const std::string& norm, MPSGraphTensor* x, MPSDataType type) {
  auto scale = mx::multiply(p.at(norm + ".weight"),
                            mx::rsqrt(mx::add(p.at(norm + ".running_var"), mx::array(nn::kBatchNormEps))));
  // MLX weights are (out, kh, kw, in); MPSGraph's HWIO is (kh, kw, in, out).
  auto weight = mx::multiply(mx::transpose(p.at(name + ".weight"), {1, 2, 3, 0}), scale);
  auto bias = mx::subtract(p.at(norm + ".bias"), mx::multiply(p.at(norm + ".running_mean"), scale));
  MPSGraphConvolution2DOpDescriptor* descriptor =
      [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                       strideInY:1
                                                 dilationRateInX:1
                                                 dilationRateInY:1
                                                          groups:1
                                                    paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                      dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                   weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
  MPSGraphTensor* y = [graph convolution2DWithSourceTensor:x
                                             weightsTensor:constant(graph, weight, type)
                                                descriptor:descriptor
                                                      name:nil];
  return [graph additionWithPrimaryTensor:y secondaryTensor:constant(graph, bias, type) name:nil];
}

MPSGraphTensor* linear(MPSGraph* graph, const Params& p, const std::string& name, MPSGraphTensor* x,
                       MPSDataType type) {
  MPSGraphTensor* y =
      [graph matrixMultiplicationWithPrimaryTensor:x
                                   secondaryTensor:constant(graph, mx::transpose(p.at(name + ".weight")), type)
                                              name:nil];
  return [graph additionWithPrimaryTensor:y secondaryTensor:constant(graph, p.at(name + ".bias"), type) name:nil];
}

// An MLX array that owns `buffer` (malloc'd).
mx::array owned(void* buffer, mx::Shape shape) {
  return mx::array(buffer, std::move(shape), mx::float32, [](void* p) { std::free(p); });
}

}  // namespace

bool MpsNet::is_available() { return MTLCreateSystemDefaultDevice() != nil; }

MpsNet::MpsNet(const AlphaZeroNet& net, bool half) : impl_(std::make_unique<Impl>()), half_(half) {
  impl_->device = MTLCreateSystemDefaultDevice();
  if (impl_->device == nil) throw std::runtime_error("no Metal device for MPSGraph");
  impl_->queue = [impl_->device newCommandQueue];
  impl_->graph_device = [MPSGraphDevice deviceWithMTLDevice:impl_->device];
  update(net);
}

MpsNet::~MpsNet() = default;

void MpsNet::update(const AlphaZeroNet& net) {
  @autoreleasepool {
    const auto& p = net.params;
    const auto& config = net.config();
    auto [height, width, planes] = config.observation_shape;
    MPSDataType type = half_ ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    MPSGraph* g = [MPSGraph new];
    MPSGraphTensor* input = [g placeholderWithShape:@[@-1, @(height), @(width), @(planes)]
                                           dataType:MPSDataTypeFloat32
                                               name:nil];
    MPSGraphTensor* x = half_ ? [g castTensor:input toType:type name:nil] : input;
    x = [g reLUWithTensor:conv_norm(g, p, "stem", "stem_norm", x, type) name:nil];
    for (int i = 0; i < config.blocks; ++i) {
      auto b = "blocks." + std::to_string(i);
      MPSGraphTensor* y = [g reLUWithTensor:conv_norm(g, p, b + ".conv1", b + ".norm1", x, type) name:nil];
      y = conv_norm(g, p, b + ".conv2", b + ".norm2", y, type);
      x = [g reLUWithTensor:[g additionWithPrimaryTensor:x secondaryTensor:y name:nil] name:nil];
    }
    MPSGraphTensor* pol = [g reLUWithTensor:conv_norm(g, p, "policy_conv", "policy_norm", x, type) name:nil];
    pol = [g reshapeTensor:pol withShape:@[@-1, @(2 * height * width)] name:nil];
    MPSGraphTensor* logits = linear(g, p, "policy_out", pol, type);
    // The softmax runs in float32: float16 has too few digits for 4,672 probabilities.
    if (half_) logits = [g castTensor:logits toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* priors = [g softMaxWithTensor:logits axis:1 name:nil];

    MPSGraphTensor* v = [g reLUWithTensor:conv_norm(g, p, "value_conv", "value_norm", x, type) name:nil];
    v = [g reshapeTensor:v withShape:@[@-1, @(height * width)] name:nil];
    v = [g reLUWithTensor:linear(g, p, "value_hidden", v, type) name:nil];
    v = linear(g, p, "value_out", v, type);
    if (half_) v = [g castTensor:v toType:MPSDataTypeFloat32 name:nil];
    v = [g tanhWithTensor:v name:nil];

    impl_->graph = g;
    impl_->input = input;
    impl_->priors = priors;
    impl_->values = v;
    impl_->observation_shape = config.observation_shape;
    impl_->num_actions = config.num_actions;
  }
}

std::pair<mx::array, mx::array> MpsNet::operator()(const mx::array& observations) {
  auto obs = mx::contiguous(mx::astype(observations, mx::float32));
  obs.eval();
  int batch = obs.shape(0);
  auto [height, width, planes] = impl_->observation_shape;
  if (obs.ndim() != 4 || obs.shape(1) != height || obs.shape(2) != width || obs.shape(3) != planes)
    throw std::invalid_argument("observations do not match the network's input shape");
  int actions = impl_->num_actions;
  float* priors = static_cast<float*>(std::malloc(sizeof(float) * batch * actions));
  float* values = static_cast<float*>(std::malloc(sizeof(float) * batch));
  if (!priors || !values) throw std::bad_alloc();
  @autoreleasepool {
    NSData* data = [NSData dataWithBytesNoCopy:const_cast<float*>(obs.data<float>())
                                        length:obs.size() * sizeof(float)
                                  freeWhenDone:NO];
    MPSGraphTensorData* feed =
        [[MPSGraphTensorData alloc] initWithDevice:impl_->graph_device
                                              data:data
                                             shape:@[@(batch), @(height), @(width), @(planes)]
                                          dataType:MPSDataTypeFloat32];
    NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* result =
        [impl_->graph runWithMTLCommandQueue:impl_->queue
                                       feeds:@{impl_->input : feed}
                               targetTensors:@[impl_->priors, impl_->values]
                            targetOperations:nil];
    [[result[impl_->priors] mpsndarray] readBytes:priors strideBytes:nil];
    [[result[impl_->values] mpsndarray] readBytes:values strideBytes:nil];
  }
  return {owned(priors, {batch, actions}), owned(values, {batch})};
}

Evaluator mps_evaluator(const BatchedGame& game, MpsNet& net) {
  return [&game, &net](const State& state) {
    auto observations = game.observe(state);
    profile::mark("observation", {observations});
    return net(observations);
  };
}

}  // namespace maz
