// here we write the neural network api

use std::collections::HashMap;
use std::rc::Rc;
use std::cell::RefCell; 
use crate::engine::ValueRef;
use rand;

pub struct Neuron  {
    pub weights: Vec<ValueRef>,
    pub bias: ValueRef,
    pub non_lin : bool,
    pub id: String,  // Add ID for labeling
}

impl Neuron {
    pub fn new(nin: usize, non_lin: bool) -> Self {
        let mut weights = Vec::new();
        for i in 0..nin {
            let w = ValueRef::new(rand::random::<f64>() * 2.0 - 1.0);
            weights.push(w);
        }
        let bias = ValueRef::new(0.0);
        Neuron { 
            weights, 
            bias, 
            non_lin,
            id: String::new(),
        }
    }
    
    pub fn new_with_id(nin: usize, non_lin: bool, layer_idx: usize, neuron_idx: usize) -> Self {
        let mut weights = Vec::new();
        for i in 0..nin {
            let w = ValueRef::new(rand::random::<f64>() * 2.0 - 1.0)
                .set_label(&format!("w_L{}_N{}_i{}", layer_idx, neuron_idx, i));
            weights.push(w);
        }
        let bias = ValueRef::new(0.0)
            .set_label(&format!("b_L{}_N{}", layer_idx, neuron_idx));
        
        Neuron { 
            weights, 
            bias, 
            non_lin,
            id: format!("L{}_N{}", layer_idx, neuron_idx),
        }
    }

    pub fn call(&self, x: &Vec<ValueRef>) -> ValueRef {
        let mut act = self.bias.clone();
        
        for (wi, xi) in self.weights.iter().zip(x.iter()) {
            let prod = (wi * xi).set_label(&format!("{}_wx", self.id));
            act = (&act + &prod).set_label(&format!("{}_sum", self.id));
        }
        
        if self.non_lin {
            act.tanh().set_label(&format!("{}_out", self.id))
        } else {
            act.set_label(&format!("{}_out", self.id))
        }
    }

    pub fn parameters(&self) -> Vec<ValueRef> {
        let mut params = self.weights.clone();
        params.push(self.bias.clone());
        params
    }
}

pub struct Layer {
    pub neurons: Vec<Neuron>,
    pub layer_idx: usize,
}

impl Layer {
    pub fn new(nin: usize, nout: usize, non_lin: bool) -> Self {
        let mut neurons = Vec::new();
        for _ in 0..nout {
            neurons.push(Neuron::new(nin, non_lin));
        }
        Layer { neurons, layer_idx: 0 }
    }
    
    pub fn new_with_id(nin: usize, nout: usize, non_lin: bool, layer_idx: usize) -> Self {
        let mut neurons = Vec::new();
        for neuron_idx in 0..nout {
            neurons.push(Neuron::new_with_id(nin, non_lin, layer_idx, neuron_idx));
        }
        Layer { neurons, layer_idx }
    }

    pub fn call(&self, x: &Vec<ValueRef>) -> Vec<ValueRef> {
        // Label inputs if they're the first layer
        let labeled_x: Vec<ValueRef> = if self.layer_idx == 0 {
            x.iter().enumerate().map(|(i, xi)| {
                xi.clone().set_label(&format!("x{}", i))
            }).collect()
        } else {
            x.clone()
        };
        
        self.neurons.iter().map(|n| n.call(&labeled_x)).collect()
    }

    pub fn parameters(&self) -> Vec<ValueRef> {
        let mut params = Vec::new();
        for neuron in &self.neurons {
            params.extend(neuron.parameters());
        }
        params
    }    
}

pub struct MLP {
    pub layers: Vec<Layer>,
}

impl MLP {
    pub fn new(nin: usize, nouts: &Vec<usize>) -> Self {
        let mut layers = Vec::new();
        let mut sz = nin;
        for (i, &nout) in nouts.iter().enumerate() {
            let non_lin = i != nouts.len() - 1; // last layer is linear
            layers.push(Layer::new_with_id(sz, nout, non_lin, i));
            sz = nout;
        }
        MLP { layers }
    }

    pub fn call(&self, x: &Vec<ValueRef>) -> Vec<ValueRef> {
        let mut out = x.clone();
        for layer in &self.layers {
            out = layer.call(&out);
        }
        out
    }
    
    // Call and return single output (for binary classification)
    pub fn forward(&self, x: &Vec<ValueRef>) -> ValueRef {
        let outputs = self.call(x);
        if outputs.len() == 1 {
            outputs[0].clone().set_label("output")
        } else {
            panic!("MLP.forward() expects single output, got {}", outputs.len());
        }
    }

    pub fn parameters(&self) -> Vec<ValueRef> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params
    }    
}