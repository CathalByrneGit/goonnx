package goonnx

// Slot zero denotes an omitted input. Constants and graph outputs keep
// their slots; intermediate slots become available after the final reader.
// Storage aliasing (views, Identity, If) still needs runtime refcounts.
type executionPlan struct {
	initial         []*Tensor
	inputs, outputs []int
	nodes           []slotPlan
}
type slotPlan struct {
	read, write, release []int
	reuseKV, consumeGQA  bool
}

func (m *Model) planSlots() executionPlan {
	p := executionPlan{initial: []*Tensor{nil}}
	ids := map[string]int{"": 0}
	last := make(map[string]int)
	for i, n := range m.nodes {
		for _, name := range n.inputs {
			last[name] = i
		}
	}
	var free []int
	slot := func(name string) int {
		if j, ok := ids[name]; ok {
			return j
		}
		j := len(p.initial)
		if len(free) > 0 && m.consts[name] == nil {
			j = free[len(free)-1]
			free = free[:len(free)-1]
		} else {
			p.initial = append(p.initial, m.consts[name])
		}
		ids[name] = j
		return j
	}
	for _, in := range m.Inputs {
		p.inputs = append(p.inputs, slot(in.Name))
	}
	var consumers map[string]int
	for i, n := range m.nodes {
		var s slotPlan
		if n.domain == "com.microsoft" && n.opType == "Attention" && n.attrInt("past_present_share_buffer", 0) != 0 && len(n.inputs) > 4 && n.inputs[4] != "" {
			if consumers == nil {
				consumers = m.consumers()
			}
			name := n.inputs[4]
			for _, input := range m.Inputs {
				if input.Name == name && consumers[name] == 1 {
					s.reuseKV = true
					break
				}
			}
		}
		if n.domain == "com.microsoft" && n.opType == "GroupQueryAttention" && len(n.inputs) >= 5 {
			if consumers == nil {
				consumers = m.consumers()
			}
			direct := 0
			for _, input := range m.Inputs {
				if (input.Name == n.inputs[3] || input.Name == n.inputs[4]) && input.Name != "" && consumers[input.Name] == 1 && m.consts[input.Name] == nil {
					direct++
				}
			}
			s.consumeGQA = direct == 2
		}
		for _, name := range n.inputs {
			s.read = append(s.read, slot(name))
		}
		for _, name := range n.outputs {
			s.write = append(s.write, slot(name))
		}
		for _, name := range n.inputs {
			if id, ok := ids[name]; ok && id != 0 && last[name] == i && !m.outNames[name] && m.consts[name] == nil {
				s.release = append(s.release, id)
				free = append(free, id)
				delete(ids, name)
			}
		}
		p.nodes = append(p.nodes, s)
	}
	for _, o := range m.Outputs {
		p.outputs = append(p.outputs, slot(o.Name))
	}
	return p
}
