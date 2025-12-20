use crate::models::*;

/// Modelo lineal de 16 segmentos (Hexadecimal Split).
pub struct SixteenSegmentLinear {
    pub splits: [f64; 15], 
    pub slopes: [f64; 16],
    pub intercepts: [f64; 16],
}

impl SixteenSegmentLinear {
    fn fit_line_through_point(xs: &[f64], ys: &[f64], anchor_x: f64, anchor_y: f64) -> f64 {
        let n = xs.len();
        if n == 0 { return 0.0; }

        let mut sum_xy_diff = 0.0;
        let mut sum_x_sq_diff = 0.0;

        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - anchor_x;
            let dy = y - anchor_y;
            sum_xy_diff += dx * dy;
            sum_x_sq_diff += dx * dx;
        }

        if sum_x_sq_diff == 0.0 { return 0.0; }
        sum_xy_diff / sum_x_sq_diff
    }

    pub fn new<T: TrainingKey>(data: &RMITrainingData<T>) -> SixteenSegmentLinear {
        let n = data.len();
        if n == 0 {
            return SixteenSegmentLinear {
                splits: [0.0; 15],
                slopes: [0.0; 16],
                intercepts: [0.0; 16],
            };
        }

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for (inp, offset) in data.iter() {
            xs.push(inp.as_float());
            ys.push(offset as f64);
        }

        let mut idxs = [0usize; 15];
        for k in 1..=15 {
            let raw_idx = (n as f64 * (k as f64 / 16.0)) as usize;
            idxs[k-1] = if raw_idx >= n { n - 1 } else { raw_idx };
        }

        let mut splits = [0.0; 15];
        let mut slopes = [0.0; 16];
        let mut intercepts = [0.0; 16];

        let mut start_idx = 0;
        let mut anchor_x = 0.0;
        let mut anchor_y = 0.0;

        for k in 0..16 {
            let slope; 
            let intercept;

            let (next_start_idx, split_val_opt) = if k < 15 {
                let end_idx = idxs[k];
                (end_idx, Some(xs[end_idx]))
            } else {
                (n, None) 
            };
            if k < 15 {
                // SEGMENTOS 1 a 15: REGRESIÓN (Mínimos Cuadrados)
                let segment_xs = &xs[start_idx..=next_start_idx];
                let segment_ys = &ys[start_idx..=next_start_idx];
                
                slope = SixteenSegmentLinear::fit_line_through_point(segment_xs, segment_ys, anchor_x, anchor_y);
                intercept = anchor_y - slope * anchor_x;
            } else {
                // SEGMENTO 16: INTERPOLACIÓN LINEAL
                let x_last = xs[n - 1];
                let y_last = ys[n - 1];

                if (x_last - anchor_x).abs() < 1e-9 {
                    slope = 0.0;
                    intercept = y_last;
                } else {
                    slope = (y_last - anchor_y) / (x_last - anchor_x);
                    intercept = anchor_y - slope * anchor_x;
                }
            }

            slopes[k] = slope;
            intercepts[k] = intercept;

            // Preparar el siguiente anclaje
            if let Some(split_val) = split_val_opt {
                splits[k] = split_val; 
                anchor_x = split_val;
                anchor_y = slope * split_val + intercept; 
                start_idx = next_start_idx;
            }
        }

        SixteenSegmentLinear {
            splits,
            slopes,
            intercepts,
        }
    }
}

impl Model for SixteenSegmentLinear {
    fn predict_to_float(&self, inp: &ModelInput) -> f64 {
        let x = inp.as_float();
        let idx = self.splits.partition_point(|&split| x > split);
        self.slopes[idx].mul_add(x, self.intercepts[idx])
    }

    fn input_type(&self) -> ModelDataType { ModelDataType::Float }
    fn output_type(&self) -> ModelDataType { ModelDataType::Float }

    fn params(&self) -> Vec<ModelParam> {
        let mut params = Vec::with_capacity(47);
        for s in self.splits.iter() { params.push((*s).into()); }
        for s in self.slopes.iter() { params.push((*s).into()); }
        for s in self.intercepts.iter() { params.push((*s).into()); }
        params
    }

    fn code(&self) -> String {
        String::from(
            "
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
}",
        )
    }

    fn function_name(&self) -> String { "sixteen_segment_linear".to_string() }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;
        self.slopes = [0.0; 16];
        self.intercepts = [c; 16];
        true
    }
}