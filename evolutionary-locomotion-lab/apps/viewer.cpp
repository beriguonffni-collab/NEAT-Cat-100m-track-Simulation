#include <iostream>
#include <string>

#include "ellab/visualization/glfw_viewer.hpp"

int main(int argc, char** argv) {
  try {
  if (argc < 2) {
    std::cerr << "Usage: ellab_viewer <run_dir> [--generation-index N]\n";
    return 1;
  }

  std::string run_dir = argv[1];
  int generation_index = -1;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--generation-index") generation_index = std::stoi(argv[i + 1]);
  }

  int rc = ellab::run_glfw_viewer(run_dir, generation_index);
  std::cerr << "[viewer] exit code: " << rc << "\n";
  return rc;
  } catch (const std::exception& ex) {
    std::cerr << "[viewer] exception: " << ex.what() << "\n";
    return 10;
  } catch (...) {
    std::cerr << "[viewer] unknown exception\n";
    return 11;
  }
}
