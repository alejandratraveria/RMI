use crate::models::*;

pub struct TwoSegmentLinear {
    pub split_x: f64,
    pub slope_left: f64,
    pub intercept_left: f64,
    pub slope_right: f64,
    pub intercept_right: f64,
}

impl TwoSegmentLinear {
    /// Ajuste lineal forzado a través del origen: y = m x.
    /// Basado en la fórmula: $$m = \frac{\sum x_i y_i}{\sum x_i^2}$$
    fn fit_line_through_origin(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len();
        if n == 0 { return 0.0; }

        let mut sum_xy = 0.0;
        let mut sum_x_squared = 0.0;

        for (&x, &y) in xs.iter().zip(ys.iter()) {
            sum_xy += x * y;
            sum_x_squared += x * x;
        }

        if sum_x_squared == 0.0 { return 0.0; }
        sum_xy / sum_x_squared
    }

    pub fn new<T: TrainingKey>(data: &RMITrainingData<T>) -> TwoSegmentLinear {
        let n = data.len();
        if n == 0 {
            return TwoSegmentLinear {
                split_x: 0.0, intercept_left: 0.0, slope_left: 0.0,
                intercept_right: 0.0, slope_right: 0.0,
            };
        }

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for (inp, offset) in data.iter() {
            xs.push(inp.as_float());
            ys.push(offset as f64);
        }

        let mut mid = n / 2;
        if mid == 0 { mid = 1; }
        if mid >= n { mid = n - 1; }

        let split_x = xs[mid];
        let (xs_left, ys_left) = (&xs[0..=mid], &ys[0..=mid]);

        // === TRAMO IZQUIERDO: Regresión por el origen ===
        let intercept_left = 0.0;
        let slope_left = TwoSegmentLinear::fit_line_through_origin(xs_left, ys_left);
        let y_split_model = slope_left * split_x;

        // === TRAMO DERECHO: Interpolación al Punto Final ===
        let x_last = xs[n - 1];
        let y_last = ys[n - 1];

        let (slope_right, intercept_right) = if (x_last - split_x).abs() < 1e-9 {
            (0.0, y_last)
        } else {
            let m = (y_last - y_split_model) / (x_last - split_x);
            let b = y_last - m * x_last;
            (m, b)
        };

        TwoSegmentLinear {
            split_x,
            slope_left,
            intercept_left,
            slope_right,
            intercept_right,
        }
    }
}

impl Model for TwoSegmentLinear {
    fn predict_to_float(&self, inp: &ModelInput) -> f64 {
        let x = inp.as_float();
        if x <= self.split_x {
            self.slope_left.mul_add(x, self.intercept_left)
        } else {
            self.slope_right.mul_add(x, self.intercept_right)
        }
    }

    fn input_type(&self) -> ModelDataType { ModelDataType::Float }
    fn output_type(&self) -> ModelDataType { ModelDataType::Float }

    fn params(&self) -> Vec<ModelParam> {
        // IMPORTANTE: Este orden debe coincidir con el infile.read en C++
        vec![
            self.split_x.into(),          // L0_P0
            self.slope_left.into(),       // L0_P1
            self.intercept_left.into(),   // L0_P2
            self.slope_right.into(),      // L0_P3
            self.intercept_right.into(),  // L0_P4
        ]
    }

    fn code(&self) -> String {
        // Código para generación de C++ estático (si se usa)
        String::from("
inline double two_segment_linear(double split_x, double m1, double b1, double m2, double b2, double inp) {
    return (inp <= split_x) ? std::fma(m1, inp, b1) : std::fma(m2, inp, b2);
}")
    }

    fn function_name(&self) -> String { "two_segment_linear".to_string() }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;
        self.slope_left = 0.0;
        self.intercept_left = c;
        self.slope_right = 0.0; 
        self.intercept_right = c;
        true
    }
}