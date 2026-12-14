// The `maz` command: train, pretrain, measure and play.

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>

#include "app/args.h"
#include "app/commands.h"

using namespace maz;
using namespace maz::app;

namespace {

const char* kUsage = R"(usage: maz <command> [options]

commands:
  train connect4|othello|chess   Gumbel self-play training (the research runner)
  pretrain DATA.npz ...          supervised chess pretraining (ChessBench / Lichess records)
  match chess|othello            score a checkpoint against Stockfish or Edax levels
  profile chess                  time the phases of one Gumbel search
  play chess|othello             play a checkpoint in the terminal
  uci                            run a chess checkpoint as a UCI engine

Options follow the scripts of the research repository, github.com/natsu0529/mac-alpha-zero
(examples/train_*.py, examples/pretrain_chess.py, benchmarks/stockfish_match.py,
benchmarks/edax_match.py). `maz --version` prints the version.
)";

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
    std::cout << kUsage;
    return argc < 2 ? 2 : 0;
  }
  std::string command = argv[1];
  if (command == "--version") {
    std::cout << "maz " << MAZ_VERSION << std::endl;
    return 0;
  }
  try {
    if (command == "train") return train_command(argc, argv);
    if (command == "pretrain") return pretrain_command(argc, argv);
    if (command == "match") return match_command(argc, argv);
    if (command == "profile") return profile_command(argc, argv);
    if (command == "play") return play_command(argc, argv);
    if (command == "uci") return uci_command(argc, argv);
    std::cerr << "unknown command " << command << "\n" << kUsage;
    return 2;
  } catch (const UsageError& error) {
    std::cerr << "maz " << command << ": " << error.what() << std::endl;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "maz " << command << ": " << error.what() << std::endl;
    return 1;
  }
}
