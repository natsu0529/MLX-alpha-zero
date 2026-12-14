#pragma once

namespace maz::app {

// Each takes the whole argv (argv[1] is the command) and returns the exit code.
int train_command(int argc, char** argv);
int pretrain_command(int argc, char** argv);
int match_command(int argc, char** argv);
int profile_command(int argc, char** argv);
int play_command(int argc, char** argv);
int uci_command(int argc, char** argv);

}  // namespace maz::app
