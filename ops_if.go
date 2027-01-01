package goonnx

import "fmt"

// If runs one of two subgraphs. The values a branch takes from the graph
// around it are added to the node's inputs after the condition, so their
// lifetimes are tracked like any other input's.

type branch struct {
	nodes   []*node
	outputs []string
}

// buildIf builds an If node and its branches.
func (m *Model) buildIf(np *nodeProto, dir extSource) (*node, []string, error) {
	var branches [2]branch
	var missing, captured []string
	seen := map[string]bool{}
	for i, name := range []string{"then_branch", "else_branch"} {
		a := np.Attrs[name]
		if a == nil || a.G == nil {
			return nil, nil, fmt.Errorf("onnx: If node %s has no %s", np.Name, name)
		}
		g := a.G
		local := map[string]bool{}
		for _, init := range g.Initializers {
			t, err := init.toTensor(dir)
			if err != nil {
				return nil, nil, err
			}
			// names in a branch shadow nothing outside it (ONNX forbids it)
			m.addInitializer(init, t)
			local[init.Name] = true
		}
		nodes, miss, err := m.buildNodes(g, dir)
		if err != nil {
			return nil, nil, err
		}
		missing = append(missing, miss...)
		capture := func(v string) {
			if v != "" && !local[v] && !seen[v] {
				seen[v] = true
				captured = append(captured, v)
			}
		}
		for _, n := range nodes {
			for _, in := range n.inputs {
				capture(in)
			}
			for _, o := range n.outputs {
				local[o] = true
			}
		}
		b := branch{nodes: nodes}
		for _, o := range g.Outputs {
			capture(o.Name) // a branch may hand an outer value straight on
			b.outputs = append(b.outputs, o.Name)
		}
		branches[i] = b
	}
	if len(np.Inputs) != 1 {
		return nil, nil, fmt.Errorf("onnx: If node %s takes %d inputs", np.Name, len(np.Inputs))
	}
	n := &node{aux: &branches, name: np.Name, opType: "If", inputs: append([]string{np.Inputs[0]}, captured...), outputs: np.Outputs, opset: m.Opset}
	n.fn = func(n *node, in []*Tensor) ([]*Tensor, error) {
		cond := in[0]
		if cond.Len() != 1 {
			return nil, fmt.Errorf("If: condition of shape %v", cond.Shape)
		}
		b := branches[1]
		if cond.AsInt()[0] != 0 {
			b = branches[0]
		}
		env := make(map[string]*Tensor, len(captured))
		for k, name := range captured {
			env[name] = in[k+1]
		}
		return m.runBranch(b, env)
	}
	return n, missing, nil
}

// runBranch runs a branch's nodes over env and the model's constants. Its
// intermediate values are left to the garbage collector.
func (m *Model) runBranch(b branch, env map[string]*Tensor) ([]*Tensor, error) {
	get := func(name string) *Tensor {
		if t := env[name]; t != nil {
			return t
		}
		return m.consts[name]
	}
	var ins []*Tensor
	for _, n := range b.nodes {
		ins = ins[:0]
		for _, name := range n.inputs {
			var t *Tensor
			if name != "" {
				if t = get(name); t == nil {
					return nil, fmt.Errorf("node %s (%s): input %q not available", n.name, n.opType, name)
				}
			}
			ins = append(ins, t)
		}
		outs, err := n.fn(n, ins)
		if err != nil {
			return nil, fmt.Errorf("node %s (%s): %w", n.name, n.opType, err)
		}
		for i, o := range n.outputs {
			if o != "" && i < len(outs) {
				env[o] = outs[i]
			}
		}
	}
	out := make([]*Tensor, len(b.outputs))
	for i, name := range b.outputs {
		if out[i] = get(name); out[i] == nil {
			return nil, fmt.Errorf("branch output %q not produced", name)
		}
	}
	return out, nil
}
