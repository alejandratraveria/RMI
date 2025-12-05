// < begin copyright > 
// Copyright Ryan Marcus 2020
//
// See root directory of this project for license terms.
//
// < end copyright > 


use crate::models::*;

/// Top-level model con dos segmentos lineales:
///   - Primer tramo: ajusta una recta sobre la primera mitad de la CDF
///     (primer 50% de las claves, en orden).
///   - Segundo tramo: ajusta otra recta sobre la segunda mitad de la CDF
///     (último 50% de las claves).
///
/// Durante el entrenamiento usa los targets reales (offsets ya escalados por
/// `RMITrainingData::set_scale`), igual que `LinearModel`, pero en lugar de una
/// única recta aprende dos, para adaptarse mejor a CDFs muy curvadas.

pub struct TwoSegmentLinear {
    pub split_x: f64,         // valor de x donde empieza el segundo tramo
    pub intercept_left: f64,
    pub slope_left: f64,
    pub intercept_right: f64,
    pub slope_right: f64,
}

impl TwoSegmentLinear {
    /// Ajuste lineal simple: y = a + b x usando mínimos cuadrados
    /// sobre los vectores xs, ys.
    fn fit_line(xs: &[f64], ys: &[f64]) -> (f64, f64) {
        let n = xs.len();
        if n == 0 {
            return (0.0, 0.0);
        }

        if n == 1 {
            return (ys[0], 0.0);
        }

        let mut mean_x = 0.0;
        let mut mean_y = 0.0;
        let mut c = 0.0;
        let mut m2 = 0.0;
        let mut count = 0u64;

        for (&x, &y) in xs.iter().zip(ys.iter()) {
            count += 1;
            let dx = x - mean_x;
            mean_x += dx / (count as f64);
            mean_y += (y - mean_y) / (count as f64);
            c += dx * (y - mean_y);

            let dx2 = x - mean_x;
            m2 += dx * dx2;
        }

        if count <= 1 {
            return (mean_y, 0.0);
        }

        let cov = c / ((count - 1) as f64);
        let var = m2 / ((count - 1) as f64);

        if var == 0.0 {
            return (mean_y, 0.0);
        }

        let slope = cov / var;
        let intercept = mean_y - slope * mean_x;
        (intercept, slope)
    }

    /// Entrena el modelo usando la CDF ordenada que viene en `data`.
    ///
    /// - Se extraen (x,y) con:
    ///     x = key como f64
    ///     y = offset escalado (igual que en `LinearModel`)
    /// - Se parte el array por número de claves: `mid = n/2`.
    /// - Se ajusta una recta independiente en cada mitad:
    ///     y ≈ a_left + b_left * x   para i <= mid
    ///     y ≈ a_right + b_right * x para i >= mid
    pub fn new<T: TrainingKey>(data: &RMITrainingData<T>) -> TwoSegmentLinear {
        let n = data.len();
        if n == 0 {
            return TwoSegmentLinear {
                split_x: 0.0,
                intercept_left: 0.0,
                slope_left: 0.0,
                intercept_right: 0.0,
                slope_right: 0.0,
            };
        }

        // Extraer xs = keys (float) y ys = offsets escalados (como en LinearModel)
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for (inp, offset) in data.iter() {
            xs.push(inp.as_float());
            ys.push(offset as f64);
        }

        // Índice que divide en dos segmentos por número de claves (mitad de la CDF)
        let mut mid = n / 2;
        if mid == 0 {
            mid = 1; // seguridad para n=1, aunque ya está tratado arriba
        }

        // x donde cambiamos de tramo
        let split_x = xs[mid];

        // Slices para cada tramo.
        // Incluimos el punto mid en ambos tramos para no dejar hueco en la frontera.
        let (xs_left, ys_left) = (&xs[0..=mid], &ys[0..=mid]);
        let (xs_right, ys_right) = (&xs[mid..], &ys[mid..]);

        // Ajustar ambas rectas por mínimos cuadrados
        let (intercept_left, slope_left) = TwoSegmentLinear::fit_line(xs_left, ys_left);
        let (mut intercept_right, slope_right) = TwoSegmentLinear::fit_line(xs_right, ys_right);

        // === Enforce continuity at split_x ===
        let y_split = intercept_left + slope_left * split_x;
        intercept_right = y_split - slope_right * split_x;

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
            // y = a_left + b_left * x
            self.slope_left.mul_add(x, self.intercept_left)
        } else {
            // y = a_right + b_right * x
            self.slope_right.mul_add(x, self.intercept_right)
        }
    }

    fn input_type(&self) -> ModelDataType {
        ModelDataType::Float
    }

    fn output_type(&self) -> ModelDataType {
        ModelDataType::Float
    }

    /// Serializar parámetros
    fn params(&self) -> Vec<ModelParam> {
        vec![
            self.split_x.into(),
            self.intercept_left.into(),
            self.slope_left.into(),
            self.intercept_right.into(),
            self.slope_right.into(),
        ]
    }

    /// Código C++ que se insertará en el fichero generado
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

    fn function_name(&self) -> String {
        "two_segment_linear".to_string()
    }

    fn set_to_constant_model(&mut self, constant: u64) -> bool {
        let c = constant as f64;

        self.intercept_left = c;
        self.slope_left = 0.0;
        self.intercept_right = c;
        self.slope_right = 0.0;
        true
    }
}
