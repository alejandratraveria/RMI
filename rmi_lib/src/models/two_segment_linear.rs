// < begin copyright > 
// Copyright Ryan Marcus 2020
//
// See root directory of this project for license terms.
//
// < end copyright > 

use crate::models::*;

/// Top-level model con dos segmentos lineales.
/// 1. Segmento Izquierdo: Regresión pasando por el origen (0,0).
/// 
/// 2. Segmento Derecho: Interpolación desde el punto de corte hasta el FINAL.
///    - Conecta (split_x, y_pred_split) con (max_key, max_pos).
pub struct TwoSegmentLinear {
    pub split_x: f64,
    pub intercept_left: f64,
    pub slope_left: f64,
    pub intercept_right: f64,
    pub slope_right: f64,
}

impl TwoSegmentLinear {
    /// Ajuste lineal forzado a través del origen: y = b x.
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

        // Definir punto de corte (mitad de los datos)
        let mut mid = n / 2;
        if mid == 0 { mid = 1; }
        
        if mid >= n { mid = n - 1; }

        let split_x = xs[mid];
        let (xs_left, ys_left) = (&xs[0..=mid], &ys[0..=mid]);

        // === TRAMO IZQUIERDO: Regresión por el origen ===
        // Ajustamos la pendiente para minimizar el error en la primera mitad.
        let intercept_left = 0.0;
        let slope_left = TwoSegmentLinear::fit_line_through_origin(xs_left, ys_left);
        let y_split_model = slope_left * split_x;

        // === TRAMO DERECHO: Anclaje al Final (Interpolación) ===
        // En lugar de regresión, forzamos que la recta termine en el último dato real.
        // Esto evita que la recta se dispare hacia arriba.
        
        let x_last = xs[n - 1];
        let y_last = ys[n - 1];

        let slope_right;
        let intercept_right;

        if (x_last - split_x).abs() < 1e-9 {
            // Caso degenerado: recta vertical o punto único. Usamos pendiente 0 o continuidad.
            slope_right = 0.0;
            intercept_right = y_last; 
        } else {
            // Pendiente que conecta el punto de corte (calculado) con el punto final real.
            slope_right = (y_last - y_split_model) / (x_last - split_x);
            
            // Calculamos intercepto: y = mx + n  ->  n = y - mx
            // Usamos el punto final para calcular n (da lo mismo usar el split point)
            intercept_right = y_last - slope_right * x_last;
        }

        TwoSegmentLinear {
            split_x,
            intercept_left,
            slope_left,
            intercept_right,
            slope_right,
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
        vec![
            self.split_x.into(),
            self.intercept_left.into(),
            self.slope_left.into(),
            self.intercept_right.into(),
            self.slope_right.into(),
        ]
    }

    fn code(&self) -> String {
        String::from(
            "
inline double two_segment_linear(double split_x,
                                 double a_left, double b_left,
                                 double a_right, double b_right,
                                 double inp) {
    if (inp <= split_x) {
        return std::fma(b_left, inp, a_left);
    } else {
        return std::fma(b_right, inp, a_right);
    }
}",
        )
    }

    fn function_name(&self) -> String { "two_segment_linear".to_string() }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;
        self.intercept_left = c;
        self.slope_left = 0.0;
        self.intercept_right = c;
        self.slope_right = 0.0;
        true
    }
}