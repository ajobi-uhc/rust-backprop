use crate::engine::ValueRef;
use std::collections::{HashSet, HashMap};
use std::fmt::Write;
use std::fs;
use std::process::Command;

pub struct GraphBuilder {
    nodes: HashSet<usize>,  // Store node IDs (memory addresses)
    edges: Vec<(usize, usize, String)>,  // (from, to, op)
    node_map: HashMap<usize, ValueRef>,  // Map IDs to ValueRefs
}

impl GraphBuilder {
    pub fn new() -> Self {
        GraphBuilder {
            nodes: HashSet::new(),
            edges: Vec::new(),
            node_map: HashMap::new(),
        }
    }
    
    // Trace the computation graph from root
    pub fn trace(&mut self, root: &ValueRef) {
        self.build(root);
    }
    
    fn build(&mut self, v: &ValueRef) {
        let id = self.get_id(v);
        
        if self.nodes.insert(id) {
            // First time seeing this node
            self.node_map.insert(id, v.clone());
            
            for child in v.prev() {
                let child_id = self.get_id(child);
                self.edges.push((child_id, id, v.op().to_string()));
                self.build(child);
            }
        }
    }
    
    fn get_id(&self, v: &ValueRef) -> usize {
        // Use the public id() method
        v.id()
    }
    
    // Generate DOT format string
    pub fn to_dot(&self, rankdir: &str) -> String {
        let mut dot = String::new();
        
        writeln!(&mut dot, "digraph G {{").unwrap();
        writeln!(&mut dot, "  rankdir={};", rankdir).unwrap();
        writeln!(&mut dot, "  node [shape=record];").unwrap();
        
        
        // Add all value nodes
        for (id, v) in &self.node_map {
            let label = v.label();
            let label_str = if !label.is_empty() {
                format!("{} | ", label)
            } else {
                String::new()
            };
            
            writeln!(
                &mut dot,
                "  n{} [label=\"{{ {}data: {:.4} | grad: {:.4} }}\"];",
                id, label_str, v.data(), v.grad()
            ).unwrap();
            
            // Add operation nodes
            if !v.op().is_empty() {
                writeln!(&mut dot, "  op{} [label=\"{}\", shape=circle];", id, v.op()).unwrap();
                writeln!(&mut dot, "  op{} -> n{};", id, id).unwrap();
            }
        }
        
        // Add edges
        for (from_id, to_id, op) in &self.edges {
            if !op.is_empty() {
                writeln!(&mut dot, "  n{} -> op{};", from_id, to_id).unwrap();
            }
        }
        
        writeln!(&mut dot, "}}").unwrap();
        dot
    }
    
    // Save as DOT file
    pub fn save_dot(&self, filename: &str, rankdir: &str) -> std::io::Result<()> {
        fs::write(filename, self.to_dot(rankdir))
    }
    
    // Render to image using graphviz (requires graphviz installed)
    pub fn render(&self, output_file: &str, format: &str, rankdir: &str) -> std::io::Result<()> {
        let dot_file = format!("{}.dot", output_file);
        self.save_dot(&dot_file, rankdir)?;
        
        let output = Command::new("dot")
            .arg(format!("-T{}", format))
            .arg(&dot_file)
            .arg("-o")
            .arg(output_file)
            .output()?;
            
        if !output.status.success() {
            eprintln!("Graphviz error: {}", String::from_utf8_lossy(&output.stderr));
        } else {
            println!("Graph saved to {}", output_file);
            // Clean up dot file
            fs::remove_file(dot_file)?;
        }
        
        Ok(())
    }
}

// Helper function for easy use
pub fn draw_dot(root: &ValueRef, output: &str, format: &str, rankdir: &str) -> std::io::Result<()> {
    let mut builder = GraphBuilder::new();
    builder.trace(root);
    builder.render(output, format, rankdir)
}