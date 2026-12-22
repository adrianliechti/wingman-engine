package grammar

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"
)

func ruleFor(t *testing.T, s string) *Rule {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		t.Fatal(err)
	}
	r, err := Compile(v)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func check(t *testing.T, r *Rule, valid, invalid []string) {
	t.Helper()
	for _, value := range valid {
		if !json.Valid([]byte(value)) {
			t.Fatal("broken fixture", value)
		}
		for width := 1; width <= len(value); width++ {
			d := New(r)
			for start := 0; start < len(value); start += width {
				piece := value[start:min(start+width, len(value))]
				if !d.Allows(piece) || !d.Push(piece) {
					t.Fatalf("rejected %q at byte %d with piece %q", value, start, piece)
				}
			}
			if !d.Complete() || d.Allows("x") {
				t.Fatalf("did not complete %q", value)
			}
		}
	}
	for _, value := range invalid {
		d := New(r)
		if d.Push(value) && d.Complete() {
			t.Errorf("accepted invalid %q", value)
		}
	}
}

func TestJSON(t *testing.T) {
	check(t, ruleFor(t, "{}"),
		[]string{`{}`, `[0,1.25e-3,-20E+4,123456,false,true,null]`, " \n [] \t", `{"x":{"y":[[],{},false]},"z":1}`, `"\uD80F\uDC0Aé中🚀\\\n\t\/\f\b\r\""`, `-0.0`, `4`},
		[]string{"", "[", "{]", `{"a":1,}`, `{"a":1,"\u0061":2}`, `["x",]`, `true false`, `[tru]`, `nul`, `012`, `--1`, `+1`, `1.`, `1e`, `-.1`, `1.e-1`, `[1e+]`, `[2..0]`, `[1 2]`, `"abc`, `"\uD80F"`, `"\udc00"`, `"\q"`, "\"\x00\"", "\"\xf4\x90\x80\x80\"", "\"\xc0\x80\"", strings.Repeat("[", maxDepth+1) + strings.Repeat("]", maxDepth+1)})
}

func TestObject(t *testing.T) {
	r := ruleFor(t, `{"type":"object","properties":{"s":{"type":"string","minLength":1,"maxLength":2},"n":{"type":["integer","null"],"minimum":12,"maximum":34},"z":{"enum":[true,null,"z"]}},"required":["s","n"],"additionalProperties":false}`)
	check(t, r, []string{`{"n":null,"s":"\ud800\udc00b"}`, `{"s":"ü🚀", "n":23, "z":true}`, `{"z":"z","s":"x","n":34}`},
		[]string{`{"s":"ab","n":23,"x":1}`, `{"s":"a"}`, `{"s":"a","n":34.0}`, `{"s":"ab","n":-3}`, `{"s":"abc","n":12}`, `{"s":"","n":22}`, `{"s":"1","s":"2","n":12}`, `{"s":"a","n":23,"z":false}`})
	d := New(r)
	if !d.Push(`{"s":"x",`) {
		t.Fatal("initial")
	}
	for _, bad := range []string{`"s`, `"x`, `}`, `"z":f`, `"n":4`, `"n":11`, `"n":3}`, `"n":-`, `"n":20}oops`} {
		if d.Allows(bad) || d.Push(bad) {
			t.Error("allowed impossible prefix", bad)
		}
	}
	if !d.Push(`"n":14}`) || !d.Done() {
		t.Fatal("candidate checks changed committed state")
	}
}

func TestArraysAndDefinitions(t *testing.T) {
	r := ruleFor(t, `{"$defs":{"n":{"type":"integer","minimum":-54,"maximum":-50}},"type":"array","minItems":1,"maxItems":2,"items":{"anyOf":[{"$ref":"#/$defs/n"},{"const":"ok"}]}}`)
	check(t, r, []string{`[-50]`, `["ok",-51]`, `[-54, "ok"]`}, []string{`[]`, `[-49]`, `[51]`, `["no"]`, `[-51,-52,-53]`})
	r = ruleFor(t, `{"type":"object","properties":{"x":{"type":"boolean"}},"additionalProperties":{"const":null},"required":["z"],"maxProperties":2}`)
	check(t, r, []string{`{"z":null}`, `{"x":true,"z":null}`, `{"z":null,"\u0078":false}`}, []string{`{"x":true}`, `{"z":12}`, `{"z":null,"a":null,"x":true}`})
}

func TestCalls(t *testing.T) {
	r, err := Calls(map[string]map[string]any{"get": {"properties": map[string]any{"a": map[string]any{"type": "integer"}}, "required": []string{"a"}, "additionalProperties": false}, "go": {"additionalProperties": false}}, ruleFor(t, `{"type":"string"}`))
	if err != nil {
		t.Fatal(err)
	}
	check(t, r, []string{`{"name": "get", "arguments":{"a":1}}`, `{"name":"go","arguments":{}}`, `{"response":"hello"}`}, []string{`{"name":"get","arguments":{}}`, `{"name":"go","arguments":{"a":1}}`, `{"name":"other","arguments":{}}`, `{"response":{}}`, `{"name":"get"}`})
}

func TestUnsupported(t *testing.T) {
	for _, bad := range []string{`{"type":"bool"}`, `{"pattern":"x"}`, `{"required":["a"],"additionalProperties":false}`, `{"properties":1}`, `{"type":"string","enum":[1]}`, `{"type":"integer","minimum":3,"maximum":2}`, `{"anyOf":[]}`, `{"$ref":"https://example.org/defs"}`, `{"$defs":{"a":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}`} {
		var schema map[string]any
		if err := json.Unmarshal([]byte(bad), &schema); err != nil {
			t.Fatal(err)
		}
		if _, err := Compile(schema); err == nil {
			t.Errorf("accepted unsupported schema %s", bad)
		}
	}
}

func FuzzJSON(f *testing.F) {
	for _, seed := range []string{`{"tool":[false,true,1.2]}`, `[0.01e-5]`, `"☃️"`, `{}`, `[1,]`, `["\u0000"]`} {
		f.Add(seed)
	}
	r, _ := Compile(map[string]any{})
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > 4096 {
			return
		}
		d := New(r)
		if d.Push(s) && d.Complete() && (!json.Valid([]byte(s)) || !utf8.ValidString(s)) {
			t.Fatalf("invalid JSON accepted: %q", s)
		}
	})
}

func TestOverlappingAlternatives(t *testing.T) {
	r := ruleFor(t, `{"type":"array","items":{"anyOf":[{"type":"number"},{"type":"integer"},{"enum":[1,2]}]}}`)
	d := New(r)
	if !d.Push("["+strings.Repeat("1,2,", 1000)) || len(d.active) != 1 || !d.Push("3]") || !d.Done() {
		t.Fatal("overlap did not converge", len(d.active))
	}
}
