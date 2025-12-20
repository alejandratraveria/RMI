// < begin copyright > 
// Copyright Ryan Marcus 2020
// 
// See root directory of this project for license terms.
// 
// < end copyright > 

use crate::models::TrainingKey;
use crate::models::*;
use crate::train::{validate, train_model, TrainedRMI};
use crate::train::lower_bound_correction::LowerBoundCorrection;
use log::*;

fn error_between(v1: u64, v2: u64, max_pred: u64) -> u64 {
    let pred1 = u64::min(v1, max_pred);
    let pred2 = u64::min(v2, max_pred);
    return u64::max(pred1, pred2) - u64::min(pred1, pred2);
}

fn build_models_from<T: TrainingKey>(data: &RMITrainingData<T>,
                                     top_model: &Box<dyn Model>,
                                     model_type: &str,
                                     start_idx: usize, end_idx: usize,
                                     first_model_idx: usize,
                                     num_models: usize) -> Vec<Box<dyn Model>> {

    assert!(end_idx > start_idx,
            "start index was {} but end index was {}",
            start_idx, end_idx);
    assert!(end_idx <= data.len());
    assert!(start_idx <= data.len());

    let dummy_md = RMITrainingData::<T>::empty();
    let mut leaf_models: Vec<Box<dyn Model>>
                            = Vec::with_capacity(num_models as usize);
    let mut second_layer_data = Vec::with_capacity((end_idx - start_idx) / num_models as usize);
    let mut last_target = first_model_idx;
            
    let bounded_it = data.iter()
        .skip(start_idx)
        .take(end_idx - start_idx);
        
    for (x, y) in bounded_it {
        let model_pred = top_model.predict_to_int(&x.to_model_input()) as usize;
        assert!(top_model.needs_bounds_check() || model_pred < first_model_idx + num_models,
                "Top model gave an index of {} which is out of bounds of {}. \
                Subset range: {} to {}",
                model_pred, start_idx + num_models, start_idx, end_idx);
        let target = usize::min(first_model_idx + num_models - 1, model_pred);
        assert!(target >= last_target);
        
        if target > last_target {
            let last_item = second_layer_data.last().copied();
            second_layer_data.push((x, y));
            
            let container = RMITrainingData::new(Box::new(second_layer_data));
            let leaf_model = train_model(model_type, &container);
            leaf_models.push(leaf_model);
            
            for _skipped_idx in (last_target+1)..target {
                leaf_models.push(train_model(model_type, &dummy_md));
            }
            assert_eq!(leaf_models.len() + first_model_idx, target);

            second_layer_data = Vec::new();

            if let Some(v) = last_item {
                second_layer_data.push(v);
            }
        }
        
        second_layer_data.push((x, y));
        last_target = target;
    }

    assert!(! second_layer_data.is_empty());
    let container = RMITrainingData::new(Box::new(second_layer_data));
    let leaf_model = train_model(model_type, &container);
    leaf_models.push(leaf_model);
    assert!(leaf_models.len() <= num_models);
    
    for _skipped_idx in (last_target+1)..(first_model_idx + num_models) as usize {
        leaf_models.push(train_model(model_type, &dummy_md));
    }
    assert_eq!(num_models as usize, leaf_models.len());
    return leaf_models;
}

pub fn train_two_layer<T: TrainingKey>(md_container: &mut RMITrainingData<T>,
                                     layer1_model: &str, layer2_model: &str,
                                     num_leaf_models: u64) -> TrainedRMI {

    validate(&[String::from("sixteen_segment_linear"), String::from(layer2_model)]);

    let num_rows = md_container.len();

    trace!("Training top-level {} model layer", "sixteen_segment_linear");
    md_container.set_scale(num_leaf_models as f64 / num_rows as f64);
    
    let top_model = train_model("sixteen_segment_linear", &md_container);

    #[cfg(debug_assertions)]
    {
        let mut last_pred = 0;
        for (x, _y) in md_container.iter_model_input() {
            let prediction = top_model.predict_to_int(&x);
            debug_assert!(prediction >= last_pred,
                          "Top model {} was non-monotonic on input {:?}",
                          "sixteen_segment_linear", x);
            last_pred = prediction;
        }
        trace!("Top model was monotonic.");
    }

    trace!("Training second-level {} model layer (num models = {})",
          layer2_model, num_leaf_models);
    md_container.set_scale(1.0);

    let midpoint_model = num_leaf_models / 2;
    let split_idx = md_container.lower_bound_by(|x| {
        let model_idx = top_model.predict_to_int(&x.0.to_model_input());
        let model_target = u64::min(num_leaf_models - 1, model_idx);
        return model_target.cmp(&midpoint_model);
    });

    if split_idx > 0 && split_idx < md_container.len() {
        let key_at = top_model.predict_to_int(&md_container.get_key(split_idx)
                                              .to_model_input());
        let key_pr = top_model.predict_to_int(&md_container.get_key(split_idx - 1)
                                              .to_model_input());
        assert!(key_at > key_pr);
    }

    let mut leaf_models = if split_idx >= md_container.len() {
        build_models_from(&md_container, &top_model, layer2_model,
                          0, md_container.len(), 0,
                          num_leaf_models as usize)
    } else {
        let split_idx_target = u64::min(num_leaf_models - 1,
                                        top_model.predict_to_int(
                                            &md_container.get_key(split_idx)
                                                .to_model_input()))
            as usize;

        let first_half_models = split_idx_target as usize;
        let second_half_models = num_leaf_models as usize - split_idx_target as usize;

        let (mut hf1, mut hf2)
            = rayon::join(|| build_models_from(&md_container, &top_model, layer2_model,
                                               0, split_idx,
                                               0,
                                               first_half_models),
                          || build_models_from(&md_container, &top_model, layer2_model,
                                               split_idx + 1, md_container.len(),
                                               split_idx_target,
                                               second_half_models));

        let mut leaf_models = Vec::new();
        leaf_models.append(&mut hf1);
        leaf_models.append(&mut hf2);
        leaf_models
    };

    trace!("Computing lower bound stats...");
    let lb_corrections = LowerBoundCorrection::new(
        |x| top_model.predict_to_int(&x.to_model_input()), num_leaf_models, md_container
    );

    trace!("Fixing empty models...");
    let mut could_not_replace = false;
    for idx in 0..(num_leaf_models as usize)-1 {
        assert_eq!(lb_corrections.first_key(idx).is_none(),
                   lb_corrections.last_key(idx).is_none());

        if lb_corrections.last_key(idx).is_none() {
            let upper_bound = lb_corrections.next_index(idx);
            if !leaf_models[idx].set_to_constant_model(upper_bound as u64) {
                could_not_replace = true;
            }
        }
    }

    if could_not_replace {
        warn!("Some empty models could not be replaced with constants, \
               negative lookup performance may be poor.");
    }
    
    trace!("Computing last level errors...");
    let mut last_layer_max_l1s = vec![(0, 0) ; num_leaf_models as usize];
    for (x, y) in md_container.iter_model_input() {
        let leaf_idx = top_model.predict_to_int(&x);
        let target = u64::min(num_leaf_models - 1, leaf_idx) as usize;
        
        let pred = leaf_models[target].predict_to_int(&x);
        let err = error_between(pred, y as u64, md_container.len() as u64);

        let cur_val = last_layer_max_l1s[target];
        last_layer_max_l1s[target] = (cur_val.0 + 1, u64::max(err, cur_val.1));
    }    

    let mut large_corrections = 0;
    for leaf_idx in 0..num_leaf_models as usize {
        let curr_err = last_layer_max_l1s[leaf_idx].1;
        let upper_error = {
            let (idx_of_next, key_of_next) = lb_corrections.next(leaf_idx);
            let pred = leaf_models[leaf_idx].predict_to_int(
                &key_of_next.minus_epsilon().to_model_input()
            );
            error_between(pred, idx_of_next as u64 + 1, md_container.len() as u64)
        };
        
        let lower_error = {
            let first_key_before = lb_corrections.prev_key(leaf_idx);

            let prev_idx = if leaf_idx == 0 { 0 } else { leaf_idx - 1 };
            let first_idx = lb_corrections.next_index(prev_idx);

            let pred = leaf_models[leaf_idx].predict_to_int(
                &first_key_before.plus_epsilon().to_model_input()
            );
            error_between(pred, first_idx as u64, md_container.len() as u64)
        };
          
        let new_err = *(&[curr_err, upper_error, lower_error]).iter().max().unwrap()
            + lb_corrections.longest_run(leaf_idx);

        let num_items_in_leaf = last_layer_max_l1s[leaf_idx].0;
        last_layer_max_l1s[leaf_idx] = (num_items_in_leaf, new_err);

        if new_err - curr_err > 512 && num_items_in_leaf > 100 {
            large_corrections += 1;
        }
    }

    if large_corrections > 1 {
        trace!("Of {} models, {} needed large lower bound corrections.",
               num_leaf_models, large_corrections);
    }
    
    // ======================================================================
    //  EXPORT: Distribution (ACTUALIZADO A 16 SEGMENTOS)
    // ======================================================================

    let mut leaf_key_count = vec![0u64; num_leaf_models as usize];
    let mut parent_segment_count = vec![0u64; 16]; 

    let params = top_model.params();
    let s1 = params[0].as_float();
    let s2 = params[1].as_float();
    let s3 = params[2].as_float();
    let s4 = params[3].as_float();
    let s5 = params[4].as_float();
    let s6 = params[5].as_float();
    let s7 = params[6].as_float();
    let s8 = params[7].as_float();
    let s9 = params[8].as_float();
    let s10 = params[9].as_float();
    let s11 = params[10].as_float();
    let s12 = params[11].as_float();
    let s13 = params[12].as_float();
    let s14 = params[13].as_float();
    let s15 = params[14].as_float();

    for (x, _y) in md_container.iter_model_input() {
        let xf = x.as_float();
        let parent_id = if xf <= s8 {
            if xf <= s4 {
                if xf <= s2 {
                    if xf <= s1 { 0 } else { 1 }
                } else {
                    if xf <= s3 { 2 } else { 3 }
                }
            } else {
                if xf <= s6 {
                    if xf <= s5 { 4 } else { 5 }
                } else {
                    if xf <= s7 { 6 } else { 7 }
                }
            }
        } else {
            if xf <= s12 {
                if xf <= s10 {
                    if xf <= s9 { 8 } else { 9 }
                } else {
                    if xf <= s11 { 10 } else { 11 }
                }
            } else {
                if xf <= s14 {
                    if xf <= s13 { 12 } else { 13 }
                } else {
                    if xf <= s15 { 14 } else { 15 }
                }
            }
        };
        
        parent_segment_count[parent_id] += 1;

        let leaf_idx = top_model.predict_to_int(&x);
        let leaf_idx = u64::min(num_leaf_models - 1, leaf_idx) as usize;
        leaf_key_count[leaf_idx] += 1;
    }

    use std::fs::File;
    use std::io::Write;

    let mut file = File::create("rmi_key_distribution.csv")
        .expect("Cannot write distribution CSV");

    writeln!(file, "leaf_id,keys").unwrap();
    for i in 0..leaf_key_count.len() {
        writeln!(file, "{},{}", i, leaf_key_count[i]).unwrap();
    }

    writeln!(file, "").unwrap();
    writeln!(file, "parent_segment,keys").unwrap();
    // Iterar hasta 16
    for i in 0..16 {
        writeln!(file, "{},{}", i, parent_segment_count[i]).unwrap();
    }

    println!(
        "[RMI TRAIN] Distribution exported: {} leafs, 16 parent segments. CSV: rmi_key_distribution.csv",
        num_leaf_models
    );

    trace!("Evaluating two-layer RMI...");
    let (m_idx, m_err) = last_layer_max_l1s
        .iter().enumerate()
        .max_by_key(|(_idx, &x)| x.1).unwrap();
    
    let model_max_error = m_err.1;
    let model_max_error_idx = m_idx;

    let model_avg_error: f64 = last_layer_max_l1s
        .iter().map(|(n, err)| n * err).sum::<u64>() as f64 / num_rows as f64;

    let model_avg_l2_error: f64 = last_layer_max_l1s
        .iter()
        .map(|(n, err)| ((n*err) as f64).powf(2.0) / num_rows as f64).sum::<f64>();
    
    let model_avg_log2_error: f64 = last_layer_max_l1s
        .iter().map(|(n, err)| (*n as f64)*((2*err + 2) as f64).log2()).sum::<f64>() / num_rows as f64;

    let model_max_log2_error: f64 = (model_max_error as f64).log2();
    
    let final_errors = last_layer_max_l1s.into_iter()
        .map(|(_n, err)| err).collect();
    
    return TrainedRMI {
        num_rmi_rows: md_container.len(),
        num_data_rows: md_container.len(),
        model_avg_error,
        model_avg_l2_error,
        model_avg_log2_error,
        model_max_error,
        model_max_error_idx,
        model_max_log2_error,
        last_layer_max_l1s: final_errors,
        rmi: vec![vec![top_model], leaf_models],
        models: format!("{},{}", "sixteen_segment_linear", layer2_model), // CAMBIO 3: Actualizar nombre
        branching_factor: num_leaf_models,
        cache_fix: None,
        build_time: 0
    };
}