package graph

import "testing"

func TestPrefillPrefix(t *testing.T) {
	for _, tc := range []struct {
		name        string
		bits        int
		last        string
		steps, tail int
	}{
		{"linear", 0, "", 2, 1},
		{"packed", 8, "", 4, 1},
		{"pooled index", 4, "index", 6, 1},
		{"recurrent", 0, "delta", 5, 1},
		{"MTP history", 0, "tap", 5, 1},
		{"assistant rings", 0, "ring", 2, 128},
		{"shared ring", 0, "shared", 6, 1},
		{"linear assistant", 0, "linear", 6, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var p Program
			x, key, value := p.Alloc(32), p.Alloc(4096), p.Alloc(4096)
			p.Op("rope4", key, x, nil, nil, 1, 32, 32, 1)
			p.Op("project", value, x, nil, nil, 32, 32, 32, 0)
			if tc.last == "index" {
				pool := p.Alloc(64)
				p.Op("pool", pool, x, nil, nil, 1, 32, 32, 0)
				p.Op("rope4", p.Alloc(1024), pool, nil, nil, 1, 32, 32, 4)
			}
			score := p.Alloc(128)
			p.Op("score", score, x, key, nil, 1, 32, 32, 1)
			p.Op("mix", x, score, value, nil, 32, 32, 32, 1)
			switch tc.last {
			case "delta":
				p.Op("delta", p.Alloc(32*33), x, nil, nil, 32, 32, 32, 1)
			case "tap":
				p.Op("tap", p.Alloc(4096), x, nil, nil, 1, 32, 32, 0)
				p.Draft = &Draft{Cache: 1}
			case "ring", "shared", "linear":
				k, v := p.Alloc(4096), p.Alloc(4096)
				slots := 128
				if tc.last == "linear" {
					slots = 0
				}
				p.Op("rope4", k, x, nil, nil, 1, 32, 32, 7).Slots = slots
				p.Op("project", v, x, nil, nil, 32, 32, 32, 0).Slots = slots
				p.Draft = &Draft{Steps: []Step{
					{Kind: "score", Dst: score, Y: k, Slots: slots},
					{Kind: "mix", Dst: x, Y: v, Slots: slots},
				}}
				if tc.last == "shared" {
					p.Op("mix", x, score, v, nil, 32, 32, 32, 1).Slots = slots
				}
			}
			p.Op("project", x, x, nil, nil, 32, 32, 0, 0)
			p.Output = len(p.Steps)
			p.Op("project", p.Alloc(256), x, nil, nil, 256, 32, 0, 0)
			if err := p.PackKV(tc.bits); err != nil {
				t.Fatal(err)
			}
			if n, tail := p.PrefillPrefix(p.Pitches()); n != tc.steps || tail != tc.tail {
				t.Fatalf("got (%d, %d), want (%d, %d)", n, tail, tc.steps, tc.tail)
			}
		})
	}
}
