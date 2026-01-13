#include <cstddef>
#include <cstdint>
namespace sorted_doubles_rmi {
bool load(char const* dataPath);
void cleanup();
const size_t RMI_SIZE = 609305848;
const uint64_t BUILD_TIME_NS = 266402707310;
const char NAME[] = "sorted_doubles_rmi";
uint64_t lookup(uint64_t key, size_t* err);
}
