#include "sorted_doubles_rmi.h"
#include "sorted_doubles_rmi_data.h"
#include <math.h>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iostream>
namespace sorted_doubles_rmi {
bool load(char const* dataPath) {
  {
    std::ifstream infile(std::filesystem::path(dataPath) / "sorted_doubles_rmi_L1_PARAMETERS", std::ios::in | std::ios::binary);
    if (!infile.good()) return false;
    L1_PARAMETERS = (char*) malloc(609305472);
    if (L1_PARAMETERS == NULL) return false;
    infile.read((char*)L1_PARAMETERS, 609305472);
    if (!infile.good()) return false;
  }
  return true;
}
void cleanup() {
    free(L1_PARAMETERS);
}

inline double sixteen_segment_linear(
    double s1, double s2, double s3, double s4, double s5, double s6, double s7, double s8,
    double s9, double s10, double s11, double s12, double s13, double s14, double s15,
    double m1, double m2, double m3, double m4, double m5, double m6, double m7, double m8,
    double m9, double m10, double m11, double m12, double m13, double m14, double m15, double m16,
    double b1, double b2, double b3, double b4, double b5, double b6, double b7, double b8,
    double b9, double b10, double b11, double b12, double b13, double b14, double b15, double b16,
    double inp) {
    
    // Búsqueda binaria desenrollada (4 niveles)
    if (inp <= s8) {
        if (inp <= s4) {
            if (inp <= s2) {
                if (inp <= s1) return std::fma(m1, inp, b1);
                else return std::fma(m2, inp, b2);
            } else {
                if (inp <= s3) return std::fma(m3, inp, b3);
                else return std::fma(m4, inp, b4);
            }
        } else {
            if (inp <= s6) {
                if (inp <= s5) return std::fma(m5, inp, b5);
                else return std::fma(m6, inp, b6);
            } else {
                if (inp <= s7) return std::fma(m7, inp, b7);
                else return std::fma(m8, inp, b8);
            }
        }
    } else {
        if (inp <= s12) {
            if (inp <= s10) {
                if (inp <= s9) return std::fma(m9, inp, b9);
                else return std::fma(m10, inp, b10);
            } else {
                if (inp <= s11) return std::fma(m11, inp, b11);
                else return std::fma(m12, inp, b12);
            }
        } else {
            if (inp <= s14) {
                if (inp <= s13) return std::fma(m13, inp, b13);
                else return std::fma(m14, inp, b14);
            } else {
                if (inp <= s15) return std::fma(m15, inp, b15);
                else return std::fma(m16, inp, b16);
            }
        }
    }
}

inline double linear(double alpha, double beta, double inp) {
    return std::fma(beta, inp, alpha);
}

inline size_t FCLAMP(double inp, double bound) {
  if (inp < 0.0) return 0;
  return (inp > bound ? bound : (size_t)inp);
}

uint64_t lookup(uint64_t key, size_t* err) {
  size_t modelIndex;
  double fpred;
  fpred = sixteen_segment_linear(L0_PARAMETER0, L0_PARAMETER1, L0_PARAMETER2, L0_PARAMETER3, L0_PARAMETER4, L0_PARAMETER5, L0_PARAMETER6, L0_PARAMETER7, L0_PARAMETER8, L0_PARAMETER9, L0_PARAMETER10, L0_PARAMETER11, L0_PARAMETER12, L0_PARAMETER13, L0_PARAMETER14, L0_PARAMETER15, L0_PARAMETER16, L0_PARAMETER17, L0_PARAMETER18, L0_PARAMETER19, L0_PARAMETER20, L0_PARAMETER21, L0_PARAMETER22, L0_PARAMETER23, L0_PARAMETER24, L0_PARAMETER25, L0_PARAMETER26, L0_PARAMETER27, L0_PARAMETER28, L0_PARAMETER29, L0_PARAMETER30, L0_PARAMETER31, L0_PARAMETER32, L0_PARAMETER33, L0_PARAMETER34, L0_PARAMETER35, L0_PARAMETER36, L0_PARAMETER37, L0_PARAMETER38, L0_PARAMETER39, L0_PARAMETER40, L0_PARAMETER41, L0_PARAMETER42, L0_PARAMETER43, L0_PARAMETER44, L0_PARAMETER45, L0_PARAMETER46, (double)key);
  modelIndex = FCLAMP(fpred, 25387728.0 - 1.0);
  fpred = linear(*((double*) (L1_PARAMETERS + (modelIndex * 24) + 0)), *((double*) (L1_PARAMETERS + (modelIndex * 24) + 8)), (double)key);
  *err = *((uint64_t*) (L1_PARAMETERS + (modelIndex * 24) + 16));

  return FCLAMP(fpred, 406203649.0 - 1.0);
}
} // namespace
