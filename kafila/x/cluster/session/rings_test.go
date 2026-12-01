package session

import (
	"math"
	"math/bits"
	"math/rand"
	"testing"
)

// Held and Karp's dynamic programme: the cheapest ring through every subset of
// members, exactly, in 2^m * m^2 steps. Too slow to plan with as sessions grow,
// it is kept here as the reference the planner's local search is held to.

// ringTable holds, for every subset of up to ringLimit members, the least cost
// of a ring through exactly that subset, a second cost that breaks ties, and
// the order achieving them.
type ringTable struct {
	n     int
	cost  []float64
	tie   []float64
	order [][]int
}

// newRingTable builds the table for n members whose directed edge i->j costs
// edge(i, j) and, among equal costs, tie(i, j). Subsets of one member cost
// nothing; a subset of two crosses its one edge both ways.
func newRingTable(n int, edge, tie func(i, j int) float64) *ringTable {
	t := &ringTable{
		n:     n,
		cost:  make([]float64, 1<<n),
		tie:   make([]float64, 1<<n),
		order: make([][]int, 1<<n),
	}
	for i := range t.cost {
		t.cost[i], t.tie[i] = math.Inf(1), math.Inf(1)
	}

	for a := range n {
		t.cost[1<<a], t.tie[1<<a], t.order[1<<a] = 0, 0, []int{a}

		// Paths from a through the members after it: dp[mask][j] is the
		// cheapest path that starts at a, visits exactly mask (a set of members
		// after a, as offsets from a+1) and ends at j.
		rest := n - a - 1
		if rest == 0 {
			continue
		}
		size := 1 << rest
		dc := make([][]float64, size)
		dt := make([][]float64, size)
		from := make([][]int8, size)
		for mask := range size {
			dc[mask] = make([]float64, rest)
			dt[mask] = make([]float64, rest)
			from[mask] = make([]int8, rest)
			for j := range rest {
				dc[mask][j], dt[mask][j], from[mask][j] = math.Inf(1), math.Inf(1), -1
			}
		}
		for j := range rest {
			dc[1<<j][j], dt[1<<j][j] = edge(a, a+1+j), tie(a, a+1+j)
		}
		for mask := 1; mask < size; mask++ {
			for j := range rest {
				if mask&(1<<j) == 0 || math.IsInf(dc[mask][j], 1) {
					continue
				}
				for k := range rest {
					if mask&(1<<k) != 0 {
						continue
					}
					next := mask | 1<<k
					c := dc[mask][j] + edge(a+1+j, a+1+k)
					ti := dt[mask][j] + tie(a+1+j, a+1+k)
					if better(c, ti, dc[next][k], dt[next][k]) {
						dc[next][k], dt[next][k], from[next][k] = c, ti, int8(j)
					}
				}
			}
		}

		// Close each path back to a. The subset is a plus mask.
		for mask := 1; mask < size; mask++ {
			best, bestTie, end := math.Inf(1), math.Inf(1), -1
			for j := range rest {
				if mask&(1<<j) == 0 || math.IsInf(dc[mask][j], 1) {
					continue
				}
				c := dc[mask][j] + edge(a+1+j, a)
				ti := dt[mask][j] + tie(a+1+j, a)
				if better(c, ti, best, bestTie) {
					best, bestTie, end = c, ti, j
				}
			}
			if end < 0 {
				continue
			}
			// Walk back from the end to recover the order.
			path := []int{}
			for m, j := mask, end; j >= 0; {
				path = append(path, a+1+j)
				prev := int(from[m][j])
				m &^= 1 << j
				j = prev
			}
			order := make([]int, 0, len(path)+1)
			order = append(order, a)
			for i := len(path) - 1; i >= 0; i-- {
				order = append(order, path[i])
			}
			full := (mask << (a + 1)) | 1<<a
			t.cost[full], t.tie[full], t.order[full] = best, bestTie, order
		}
	}
	return t
}

// best is the cheapest ring through the members in mask: their order,
// starting at the lowest, and its cost.
func (t *ringTable) best(mask int) ([]int, float64, bool) {
	if mask <= 0 || mask >= len(t.cost) || t.order[mask] == nil {
		return nil, 0, false
	}
	return t.order[mask], t.cost[mask], true
}

// bruteRing is the cheapest ring through the members in mask, by trying every
// order with the lowest member first: the definition the table must match.
func bruteRing(mask int, edge func(i, j int) float64) float64 {
	var members []int
	for i := 0; mask>>i != 0; i++ {
		if mask&(1<<i) != 0 {
			members = append(members, i)
		}
	}
	if len(members) == 1 {
		return 0
	}
	best := math.Inf(1)
	rest := members[1:]
	var walk func(at int)
	walk = func(at int) {
		if at == len(rest) {
			c, prev := 0.0, members[0]
			for _, m := range rest {
				c += edge(prev, m)
				prev = m
			}
			c += edge(prev, members[0])
			best = math.Min(best, c)
			return
		}
		for i := at; i < len(rest); i++ {
			rest[at], rest[i] = rest[i], rest[at]
			walk(at + 1)
			rest[at], rest[i] = rest[i], rest[at]
		}
	}
	walk(0)
	return best
}

// The table's ring for every subset is as cheap as the cheapest order, its
// recorded order costs what it claims, and it visits exactly the subset.
func TestTheRingTableMatchesEveryOrderForEverySubset(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for range 40 {
		n := 1 + rng.Intn(7)
		w := make([][]float64, n)
		for i := range w {
			w[i] = make([]float64, n)
			for j := range w[i] {
				w[i][j] = math.Round(rng.Float64()*200) / 2 // ties happen
			}
		}
		edge := func(i, j int) float64 { return w[i][j] }
		table := newRingTable(n, edge, func(int, int) float64 { return 0 })
		for mask := 1; mask < 1<<n; mask++ {
			order, cost, ok := table.best(mask)
			if !ok {
				t.Fatalf("n=%d mask=%b: no ring", n, mask)
			}
			if want := bruteRing(mask, edge); math.Abs(cost-want) > 1e-9 {
				t.Fatalf("n=%d mask=%b: table %.2f, cheapest order %.2f", n, mask, cost, want)
			}
			if len(order) != bits.OnesCount(uint(mask)) {
				t.Fatalf("n=%d mask=%b: order %v visits the wrong members", n, mask, order)
			}
			seen, c := 0, 0.0
			for i, m := range order {
				seen |= 1 << m
				if len(order) > 1 {
					c += edge(m, order[(i+1)%len(order)])
				}
			}
			if seen != mask || math.Abs(c-cost) > 1e-9 {
				t.Fatalf("n=%d mask=%b: order %v covers %b and costs %.2f, table says %.2f", n, mask, order, seen, c, cost)
			}
		}
	}
}

// Among rings of equal cost the second cost decides.
func TestTheRingTableBreaksTiesOnTheSecondCost(t *testing.T) {
	// Four members, every edge the same cost: every ring ties. The second cost
	// makes 0-2 and 1-3 expensive, so the cheap ring avoids both.
	edge := func(int, int) float64 { return 1 }
	tie := func(i, j int) float64 {
		if (i == 0 && j == 2) || (i == 2 && j == 0) || (i == 1 && j == 3) || (i == 3 && j == 1) {
			return 10
		}
		return 0
	}
	order, _, _ := newRingTable(4, edge, tie).best(0b1111)
	for i := range order {
		a, b := order[i], order[(i+1)%len(order)]
		if tie(a, b) > 0 {
			t.Errorf("ring %v crosses %d-%d, which the second cost rules out", order, a, b)
		}
	}
}
