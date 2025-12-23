use crate::models::*;

/// Modelo lineal de 8 segmentos (Octal Split).
pub struct EightSegmentLinear {
    pub splits: [f64; 7], 
    pub slopes: [f64; 8],
    pub intercepts: [f64; 8],
}

impl EightSegmentLinear {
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

    pub fn new<T: TrainingKey>(data: &RMITrainingData<T>) -> EightSegmentLinear {
        let n = data.len();
        if n == 0 {
            return EightSegmentLinear {
                splits: [0.0; 7],
                slopes: [0.0; 8],
                intercepts: [0.0; 8],
            };
        }

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for (inp, offset) in data.iter() {
            xs.push(inp.as_float());
            ys.push(offset as f64);
        }

        // Calcular índices de corte
        let mut idxs = [0usize; 7];
        for k in 1..=7 {
            let raw_idx = (n as f64 * (k as f64 / 8.0)) as usize;
            idxs[k-1] = if raw_idx >= n { n - 1 } else { raw_idx };
        }

        let mut splits = [0.0; 7];
        let mut slopes = [0.0; 8];
        let mut intercepts = [0.0; 8];

        let mut start_idx = 0;
        let mut anchor_x = 0.0; 
        let mut anchor_y = 0.0;

        for k in 0..8 {
            let slope;
            let intercept;

            // Determinar rango de datos
            let (next_start_idx, split_val_opt) = if k < 7 {
                let end_idx = idxs[k];
                (end_idx, Some(xs[end_idx]))
            } else {
                (n, None) 
            };

            // === LÓGICA MODIFICADA ===
            if k < 7 {
                // Segmentos 0 a 6: REGRESIÓN (Mínimos cuadrados anclados)
                let segment_xs = &xs[start_idx..=next_start_idx];
                let segment_ys = &ys[start_idx..=next_start_idx];
                
                slope = EightSegmentLinear::fit_line_through_point(segment_xs, segment_ys, anchor_x, anchor_y);
                intercept = anchor_y - slope * anchor_x;
            } else {
                // Segmento 7 (Último): INTERPOLACIÓN LINEAL
                // Conecta el punto anterior con el ÚLTIMO dato real (xs[n-1], ys[n-1]).
                // Esto garantiza que la predicción máxima sea exactamente N-1.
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

            if let Some(split_val) = split_val_opt {
                splits[k] = split_val; 
                anchor_x = split_val;
                anchor_y = slope * split_val + intercept; 
                start_idx = next_start_idx;
            }
        }

        EightSegmentLinear {
            splits,
            slopes,
            intercepts,
        }
    }
}

impl Model for EightSegmentLinear {
    fn predict_to_float(&self, inp: &ModelInput) -> f64 {
        let x = inp.as_float();
        let idx = self.splits.partition_point(|&split| x > split);
        self.slopes[idx].mul_add(x, self.intercepts[idx])
    }

    fn input_type(&self) -> ModelDataType { ModelDataType::Float }
    fn output_type(&self) -> ModelDataType { ModelDataType::Float }

    fn params(&self) -> Vec<ModelParam> {
        let mut params = Vec::with_capacity(23);
        for s in self.splits.iter() { params.push((*s).into()); }
        for s in self.slopes.iter() { params.push((*s).into()); }
        for s in self.intercepts.iter() { params.push((*s).into()); }
        params
    }

    fn code(&self) -> String {
        String::from(
            "
inline double eight_segment_linear(
    double s1, double s2, double s3, double s4, double s5, double s6, double s7,
    double m1, double m2, double m3, double m4, double m5, double m6, double m7, double m8,
    double b1, double b2, double b3, double b4, double b5, double b6, double b7, double b8,
    double inp) {
    
    // Búsqueda binaria desenrollada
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
}",
        )
    }

    fn function_name(&self) -> String { "eight_segment_linear".to_string() }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;
        self.slopes = [0.0; 8];
        self.intercepts = [c; 8];
        true
    }
}