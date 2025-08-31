mod engine;
mod viz;
mod nn;
mod data;


fn main() {
    let (data_x, data_y) = data::test_nn();
    let mut mlp = nn::MLP::new(3, &vec![4,4,1]);
    // convert data_x to ValueRef
    let data_x: Vec<Vec<engine::ValueRef>> = data_x.iter().map(|row| {
        row.iter().map(|&v| engine::ValueRef::new(v)).collect()
    }).collect();
    
    for epoch in 0..100 {
        let mut total_loss = engine::ValueRef::new(0.0);
        for (x, &y) in data_x.iter().zip(data_y.iter()) {
            let y_pred: Vec<engine::ValueRef> = mlp.call(x);
            let loss = (&y_pred[0] - &engine::ValueRef::new(y[0])).pow(2.0);
            total_loss = &total_loss + &loss;
        }
        // zero grads
        for p in mlp.parameters() {
            p.set_grad(0.0);
        }
        total_loss.backward();
        
        // update weights with SGD
        let lr = 0.01;
        for p in mlp.parameters() {
            let new_data = p.data() - lr * p.grad();
            // update the data in-place
            p.set_data(new_data);
        }
        
        if epoch % 10 == 0 {
            println!("Epoch {}: loss = {:.4}", epoch, total_loss.data());
        }
    }
}

fn sample_test() {
    let x1 = engine::ValueRef::with_label(2.0, "x1");
    let x2 = engine::ValueRef::with_label(0.0, "x2");
    let w1  = engine::ValueRef::with_label(-3.0, "w1");
    let w2  = engine::ValueRef::with_label(1.0, "w2");
    let b = engine::ValueRef::with_label(6.881373587019543, "b");
    // x1*w1 + x2*w2 + b
    let x1w1 = (&x1 * &w1).set_label("x1w1");
    let x2w2 = (&x2 * &w2).set_label("x2w2");
    let x1w1x2w2 = (&x1w1 + &x2w2).set_label("x1w1 + x2w2");
    let n = (&x1w1x2w2 + &b).set_label("n");
    let o = n.tanh().set_label("o");


    // Backpropagation
    o.backward();
    
    // draw dot
    let mut builder = viz::GraphBuilder::new();
    builder.trace(&o);
    builder.save_dot("manual_backpropagation.dot", "LR").unwrap();

}

/*

dL/dx2w2 = 0.5
dL/dx2 = ??
dL/dx2 = dx2w2/dx2 * dL/dx2w2

x2w2 = x2 * w2
dx2w2/dx2 = w2
dL/dx2 = w2 * 0.5 = 1


*/