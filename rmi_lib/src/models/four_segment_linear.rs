use crate::models::*;

/// Modelo lineal de 4 segmentos.
pub struct FourSegmentLinear {
    pub split_1: f64,
    pub split_2: f64,
    pub split_3: f64,
    
    pub slope1: f64, pub intercept1: f64,
    pub slope2: f64, pub intercept2: f64,
    pub slope3: f64, pub intercept3: f64,
    pub slope4: f64, pub intercept4: f64,
}

impl FourSegmentLinear {
    /// Ajuste lineal forzado a través de un punto específico (anchor_x, anchor_y).
    /// Matemáticamente, trasladamos el sistema de coordenadas al anchor y hacemos
    /// regresión por el origen.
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

    pub fn new<T: TrainingKey>(data: &RMITrainingData<T>) -> FourSegmentLinear {
        let n = data.len();
        if n == 0 {
            return FourSegmentLinear {
                split_1: 0.0, split_2: 0.0, split_3: 0.0,
                slope1: 0.0, intercept1: 0.0,
                slope2: 0.0, intercept2: 0.0,
                slope3: 0.0, intercept3: 0.0,
                slope4: 0.0, intercept4: 0.0,
            };
        }

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for (inp, offset) in data.iter() {
            xs.push(inp.as_float());
            ys.push(offset as f64);
        }

        let idx1 = (n as f64 * 0.25) as usize;
        let idx2 = (n as f64 * 0.50) as usize;
        let idx3 = (n as f64 * 0.75) as usize;
        
        // Proteccion para datasets muy pequeños
        let i1 = if idx1 >= n { n - 1 } else { idx1 };
        let i2 = if idx2 >= n { n - 1 } else { idx2 };
        let i3 = if idx3 >= n { n - 1 } else { idx3 };

        let split_1 = xs[i1];
        let split_2 = xs[i2];
        let split_3 = xs[i3];

        // === SEGMENTO 1: Regresión anclada en (0,0) ===
        let slope1 = FourSegmentLinear::fit_line_through_point(&xs[0..=i1], &ys[0..=i1], 0.0, 0.0);
        let intercept1 = 0.0;
        let y_at_split1 = slope1 * split_1 + intercept1;


        // === SEGMENTO 2: Regresión anclada en (split_1, y_at_split1) ===
        let slope2 = FourSegmentLinear::fit_line_through_point(
            &xs[i1..=i2], 
            &ys[i1..=i2], 
            split_1, 
            y_at_split1
        );
        let intercept2 = y_at_split1 - slope2 * split_1;
        let y_at_split2 = slope2 * split_2 + intercept2;


        // === SEGMENTO 3: Regresión anclada en (split_2, y_at_split2) ===
        let slope3 = FourSegmentLinear::fit_line_through_point(
            &xs[i2..=i3], 
            &ys[i2..=i3], 
            split_2, 
            y_at_split2
        );
        let intercept3 = y_at_split2 - slope3 * split_2;
        let y_at_split3 = slope3 * split_3 + intercept3;


        // === SEGMENTO 4: Mix Regresion y Interpolación ===
        let slope_reg = FourSegmentLinear::fit_line_through_point(
            &xs[i3..n], 
            &ys[i3..n], 
            split_3, 
            y_at_split3
        );
        let x_last = xs[n - 1];
        let y_last = ys[n - 1];
        let n_float = n as f64;
        let tolerance = n_float * 0.001;
        let slope_limit = (y_last + tolerance - y_at_split3) / (x_last - split_3);
        let slope4 = f64::min(slope_reg, slope_limit);
        let intercept4 = y_at_split3 - slope4 * split_3;

        FourSegmentLinear {
            split_1, split_2, split_3,
            slope1, intercept1,
            slope2, intercept2,
            slope3, intercept3,
            slope4, intercept4,
        }
    }
}

impl Model for FourSegmentLinear {
    fn predict_to_float(&self, inp: &ModelInput) -> f64 {
        let x = inp.as_float();
        if x <= self.split_1 {
            self.slope1.mul_add(x, self.intercept1)
        } else if x <= self.split_2 {
            self.slope2.mul_add(x, self.intercept2)
        } else if x <= self.split_3 {
            self.slope3.mul_add(x, self.intercept3)
        } else {
            self.slope4.mul_add(x, self.intercept4)
        }
    }

    fn input_type(&self) -> ModelDataType { ModelDataType::Float }
    fn output_type(&self) -> ModelDataType { ModelDataType::Float }

    fn params(&self) -> Vec<ModelParam> {
        vec![
            self.split_1.into(), self.split_2.into(), self.split_3.into(),
            self.slope1.into(), self.intercept1.into(),
            self.slope2.into(), self.intercept2.into(),
            self.slope3.into(), self.intercept3.into(),
            self.slope4.into(), self.intercept4.into(),
        ]
    }

    fn code(&self) -> String {
        String::from(
            "
inline double four_segment_linear(double s1, double s2, double s3,
                                  double m1, double b1,
                                  double m2, double b2,
                                  double m3, double b3,
                                  double m4, double b4,
                                  double inp) {
    if (inp <= s1) {
        return std::fma(m1, inp, b1);
    } else if (inp <= s2) {
        return std::fma(m2, inp, b2);
    } else if (inp <= s3) {
        return std::fma(m3, inp, b3);
    } else {
        return std::fma(m4, inp, b4);
    }
}",
        )
    }

    fn function_name(&self) -> String { "four_segment_linear".to_string() }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;
        self.slope1 = 0.0; self.intercept1 = c;
        self.slope2 = 0.0; self.intercept2 = c;
        self.slope3 = 0.0; self.intercept3 = c;
        self.slope4 = 0.0; self.intercept4 = c;
        true
    }
}