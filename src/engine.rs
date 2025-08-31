use std::ops::{Add, Mul, Sub};
use std::rc::Rc;
use std::cell::RefCell;

// The backward function now takes the output node's gradient as a parameter
type BackwardFn = Rc<dyn Fn(f64)>;

#[derive(Clone)]
struct ValueData {
    data: RefCell<f64>,
    grad: RefCell<f64>,
    _op: String,
    _prev: Vec<ValueRef>,
    _backward: RefCell<Option<BackwardFn>>,
    label: RefCell<String>,
}

impl std::fmt::Debug for ValueData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueData")
            .field("data", &self.data)
            .field("grad", &self.grad)
            .field("label", &self.label)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct ValueRef(Rc<ValueData>);

impl ValueRef {
    pub fn new(data: f64) -> Self {
        ValueRef(Rc::new(ValueData {
            data: RefCell::new(data),
            grad: RefCell::new(0.0),
            _prev: vec![],
            _op: String::new(),
            label: RefCell::new(String::new()),
            _backward: RefCell::new(None),
        }))
    }
    
    pub fn with_label(data: f64, label: &str) -> Self {
        let v = Self::new(data);
        v.set_label(label);
        v
    }

    fn with_backward(data: f64, prev: Vec<ValueRef>, op: &str, backward: BackwardFn) -> Self {
        ValueRef(Rc::new(ValueData {
            data: RefCell::new(data),
            grad: RefCell::new(0.0),
            _prev: prev,
            _op: op.to_string(),
            label: RefCell::new(String::new()),
            _backward: RefCell::new(Some(backward)),
        }))
    }
    
    pub fn data(&self) -> f64 {
        *self.0.data.borrow()
    }

    pub fn grad(&self) -> f64 {
        *self.0.grad.borrow()
    }
    
    pub fn set_grad(&self, grad: f64) {
        *self.0.grad.borrow_mut() = grad;
    }

    pub fn add_to_grad(&self, grad: f64) {
        *self.0.grad.borrow_mut() += grad;
    }

    pub fn prev(&self) -> &Vec<ValueRef> {
        &self.0._prev
    }
    
    pub fn op(&self) -> &str {
        &self.0._op
    }
    
    pub fn label(&self) -> String {
        self.0.label.borrow().clone()
    }
    
    pub fn set_label(&self, label: &str) -> Self {
        *self.0.label.borrow_mut() = label.to_string();
        self.clone()
    }

    pub fn set_data(&self, data: f64) {
        *self.0.data.borrow_mut() = data;
    }
    
    pub fn print(&self) {
        let label = self.label();
        let label_str = if !label.is_empty() {
            format!(" [{}]", label)
        } else {
            String::new()
        };
        
        println!("Value(data={:.4}, grad={:.4}, op='{}'){}", 
                 self.data(), self.grad(), self.op(), label_str);
    } 

    pub fn build_topo(&self, visited: &mut std::collections::HashSet<usize>, topo: &mut Vec<ValueRef>) {
        if !visited.contains(&self.id()) {
            visited.insert(self.id());
            for child in self.prev() {
                child.build_topo(visited, topo);
            }
            topo.push(self.clone());
        }
    }

    pub fn backward(&self) {
        let mut topo = Vec::new();
        let mut visited = std::collections::HashSet::new();

        self.build_topo(&mut visited, &mut topo);
        
        self.set_grad(1.0);
        
        // Apply chain rule in reverse topological order
        for node in topo.iter().rev() {
            // Pass the node's gradient to its backward function
            if let Some(backward_fn) = node.0._backward.borrow().as_ref() {
                backward_fn(node.grad());
            }
        }
    }       

    pub fn zero_grad(&self) {
        let mut topo = Vec::new();
        let mut visited = std::collections::HashSet::new();
        
        self.build_topo(&mut visited, &mut topo);
        
        for node in topo.iter() {
            node.set_grad(0.0);
        }
    }
    
    pub fn id(&self) -> usize {
        std::rc::Rc::as_ptr(&self.0) as usize
    }

    pub fn tanh(&self) -> ValueRef {
        let t = self.data().tanh();
        let self_clone = self.clone();
        
        ValueRef::with_backward(t, vec![self.clone()], "tanh", 
            Rc::new(move |grad| {
                // d(tanh(x))/dx = 1 - tanh^2(x)
                self_clone.add_to_grad(grad * (1.0 - t * t));
            })
        )
    }

    pub fn pow(&self, exponent: f64) -> ValueRef {
        let p = self.data().powf(exponent);
        let self_clone = self.clone();
        
        ValueRef::with_backward(p, vec![self.clone()], &format!("pow({})", exponent),
            Rc::new(move |grad| {
                // d(x^n)/dx = n*x^(n-1)
                self_clone.add_to_grad(grad * exponent * self_clone.data().powf(exponent - 1.0));
            })
        )
    }

    pub fn visualize(&self, filename: &str) -> std::io::Result<()> {
        crate::viz::draw_dot(self, filename, "svg", "LR")
    }
}

// Addition
impl Add for &ValueRef {
    type Output = ValueRef;

    fn add(self, rhs: &ValueRef) -> ValueRef {
        let self_clone = self.clone();
        let rhs_clone = rhs.clone();
        
        ValueRef::with_backward(
            self.data() + rhs.data(),
            vec![self.clone(), rhs.clone()],
            "+",
            Rc::new(move |grad| {
                // For addition, gradient just passes through
                self_clone.add_to_grad(grad);
                rhs_clone.add_to_grad(grad);
            })
        )
    }
}

impl Add for ValueRef {
    type Output = ValueRef;
    fn add(self, rhs: ValueRef) -> ValueRef {
        (&self).add(&rhs)
    }
}

impl Add<&ValueRef> for ValueRef {
    type Output = ValueRef;
    fn add(self, rhs: &ValueRef) -> ValueRef {
        (&self).add(rhs)
    }
}

impl Add<ValueRef> for &ValueRef {
    type Output = ValueRef;
    fn add(self, rhs: ValueRef) -> ValueRef {
        self.add(&rhs)
    }
}

// Multiplication
impl Mul for &ValueRef {
    type Output = ValueRef;

    fn mul(self, rhs: &ValueRef) -> ValueRef {
        let self_clone = self.clone();
        let rhs_clone = rhs.clone();
        let self_data = self.data();
        let rhs_data = rhs.data();
        
        ValueRef::with_backward(
            self_data * rhs_data,
            vec![self.clone(), rhs.clone()],
            "*",
            Rc::new(move |grad| {
                // For multiplication: d(a*b)/da = b, d(a*b)/db = a
                self_clone.add_to_grad(rhs_data * grad);
                rhs_clone.add_to_grad(self_data * grad);
            })
        )
    }
}

impl Mul for ValueRef {
    type Output = ValueRef;
    fn mul(self, rhs: ValueRef) -> ValueRef {
        (&self).mul(&rhs)
    }
}

impl Mul<&ValueRef> for ValueRef {
    type Output = ValueRef;
    fn mul(self, rhs: &ValueRef) -> ValueRef {
        (&self).mul(rhs)
    }
}

impl Mul<ValueRef> for &ValueRef {
    type Output = ValueRef;
    fn mul(self, rhs: ValueRef) -> ValueRef {
        self.mul(&rhs)
    }
}

// Subtraction
impl Sub for &ValueRef {
    type Output = ValueRef;

    fn sub(self, rhs: &ValueRef) -> ValueRef {
        let self_clone = self.clone();
        let rhs_clone = rhs.clone();
        
        ValueRef::with_backward(
            self.data() - rhs.data(),
            vec![self.clone(), rhs.clone()],
            "-",
            Rc::new(move |grad| {
                // For subtraction: d(a-b)/da = 1, d(a-b)/db = -1
                self_clone.add_to_grad(grad);
                rhs_clone.add_to_grad(-grad);
            })
        )
    }
}

impl Sub for ValueRef {
    type Output = ValueRef;
    fn sub(self, rhs: ValueRef) -> ValueRef {
        (&self).sub(&rhs)
    }
}

impl Sub<&ValueRef> for ValueRef {
    type Output = ValueRef;
    fn sub(self, rhs: &ValueRef) -> ValueRef {
        (&self).sub(rhs)
    }
}

impl Sub<ValueRef> for &ValueRef {
    type Output = ValueRef;
    fn sub(self, rhs: ValueRef) -> ValueRef {
        self.sub(&rhs)
    }
}