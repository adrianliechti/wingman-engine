// Package grammar constrains token pieces to prefixes of a JSON value.
// Rules are immutable. Every generation owns a separate Decoder.
package grammar

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
)

type kind uint8

const (
	object kind = 1 << iota
	array
	text
	integer
	number
	boolean
	null
	all = object | array | text | integer | number | boolean | null
)

var types = map[string]kind{"object": object, "array": array, "string": text, "integer": integer, "number": number, "boolean": boolean, "null": null}

type field struct {
	value    *Rule
	quoted   string
	required bool
}

type Rule struct {
	kinds                        kind
	choices                      []*Rule
	literal                      string
	fields                       map[string]field
	extra, items                 *Rule
	required                     int
	first                        string
	minProperties, maxProperties int
	minItems, maxItems           int
	minLength, maxLength         int
	bounded                      bool
	minimum, maximum             int64
}

func newRule(k kind) *Rule {
	return &Rule{kinds: k, maxProperties: math.MaxInt, maxItems: math.MaxInt, maxLength: math.MaxInt, minimum: math.MinInt64, maximum: math.MaxInt64}
}

var anyValue = newRule(all)

func init() { anyValue.extra, anyValue.items = anyValue, anyValue }

const maxDepth = 128

// Compile accepts JSON-serializable Go maps, including typed slices. Reject
// unsupported assertions instead of silently generating a weaker language.
func Compile(schema map[string]any) (*Rule, error) {
	if schema == nil {
		return nil, errors.New("missing JSON schema")
	}
	data, err := json.Marshal(schema)
	if err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var root map[string]any
	if err := decoder.Decode(&root); err != nil {
		return nil, err
	}
	c := compiler{root: root, refs: make(map[string]*Rule)}
	r, err := c.rule(root, 0)
	if err != nil {
		return nil, err
	}
	return checked(r)
}

// Shared definitions can expand into far more alternatives than the size
// of the schema suggests. Bound simultaneous paths before generation.
func checked(root *Rule) (*Rule, error) {
	const maxBranches = 1024
	memo := map[*Rule]int{nil: 0, anyValue: 1}
	var width func(*Rule) int
	width = func(r *Rule) int {
		if n, ok := memo[r]; ok {
			return n
		}
		n := 0
		for _, v := range r.choices {
			n += width(v)
			if n > maxBranches {
				break
			}
		}
		n = max(1, n, width(r.items), width(r.extra))
		for _, f := range r.fields {
			n = max(n, width(f.value))
		}
		memo[r] = n
		return n
	}
	if width(root) > maxBranches {
		return nil, errors.New("too many simultaneous JSON schema alternatives")
	}
	return root, nil
}

type compiler struct {
	root  map[string]any
	refs  map[string]*Rule
	nodes int
}

func (c *compiler) rule(value any, depth int) (*Rule, error) {
	c.nodes++
	if depth > maxDepth || c.nodes > 16384 {
		return nil, errors.New("JSON schema is too complex")
	}
	if value == true {
		return anyValue, nil
	}
	m, ok := value.(map[string]any)
	if !ok {
		return nil, errors.New("expected a schema object")
	}
	keys := 0
	for key := range m {
		switch key {
		case "title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions", "deprecated", "readOnly", "writeOnly":
			continue
		case "type", "enum", "const", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "minProperties", "maxProperties", "minLength", "maxLength", "minimum", "maximum", "anyOf", "$ref":
			keys++
		default:
			return nil, fmt.Errorf("unsupported JSON schema keyword %q", key)
		}
	}
	if raw, ok := m["$ref"]; ok {
		ref, _ := raw.(string)
		parts := strings.Split(ref, "/")
		if keys != 1 || len(parts) != 3 || parts[0] != "#" || parts[1] != "$defs" && parts[1] != "definitions" {
			return nil, errors.New("only standalone local definition references are supported")
		}
		if r, found := c.refs[ref]; found {
			if r == nil {
				return nil, errors.New("recursive JSON schemas are unsupported")
			}
			return r, nil
		}
		defs, _ := c.root[parts[1]].(map[string]any)
		name := strings.ReplaceAll(strings.ReplaceAll(parts[2], "~1", "/"), "~0", "~")
		c.refs[ref] = nil
		r, err := c.rule(defs[name], depth+1)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", ref, err)
		}
		c.refs[ref] = r
		return r, nil
	}
	if raw, ok := m["anyOf"]; ok {
		options, _ := raw.([]any)
		if keys != 1 || len(options) == 0 {
			return nil, errors.New("expected a standalone nonempty anyOf")
		}
		r := newRule(0)
		for _, v := range options {
			child, err := c.rule(v, depth+1)
			if err != nil {
				return nil, err
			}
			r.choices = append(r.choices, child)
		}
		return r, nil
	}
	k := kind(0)
	if raw, has := m["type"]; has {
		list, ok := raw.([]any)
		if !ok {
			list = []any{raw}
		}
		for _, v := range list {
			name, _ := v.(string)
			if types[name] == 0 || k&types[name] != 0 {
				return nil, fmt.Errorf("invalid JSON schema type %v", v)
			}
			k |= types[name]
		}
		if k == 0 {
			return nil, errors.New("empty JSON schema type")
		}
	} else {
		k = all
	}
	r := newRule(k)
	r.extra, r.items = anyValue, anyValue
	for key, p := range map[string]*int{"minProperties": &r.minProperties, "maxProperties": &r.maxProperties, "minItems": &r.minItems, "maxItems": &r.maxItems, "minLength": &r.minLength, "maxLength": &r.maxLength} {
		if raw, ok := m[key]; ok {
			v, ok := raw.(json.Number)
			n, err := v.Int64()
			if !ok || err != nil || n < 0 || n > math.MaxInt {
				return nil, fmt.Errorf("expected nonnegative integer for %s", key)
			}
			*p = int(n)
		}
	}
	if r.minItems > r.maxItems || r.minLength > r.maxLength || r.minProperties > r.maxProperties {
		return nil, errors.New("inconsistent JSON schema limits")
	}
	for key, p := range map[string]*int64{"minimum": &r.minimum, "maximum": &r.maximum} {
		if raw, ok := m[key]; ok {
			v, ok := raw.(json.Number)
			n, err := v.Int64()
			if !ok || err != nil || k&integer == 0 || k&number != 0 {
				return nil, fmt.Errorf("%s requires an integer schema and bound", key)
			}
			*p = n
			r.bounded = true
		}
	}
	if r.minimum > r.maximum {
		return nil, errors.New("minimum exceeds maximum")
	}
	if item, ok := m["items"]; ok {
		var err error
		r.items, err = c.rule(item, depth+1)
		if err != nil {
			return nil, fmt.Errorf("items: %w", err)
		}
	}
	if extra, ok := m["additionalProperties"]; ok {
		if extra == false {
			r.extra = nil
		} else {
			var err error
			r.extra, err = c.rule(extra, depth+1)
			if err != nil {
				return nil, fmt.Errorf("additionalProperties: %w", err)
			}
		}
	}
	r.fields = make(map[string]field)
	if props, ok := m["properties"]; ok {
		fields, ok := props.(map[string]any)
		if !ok {
			return nil, errors.New("properties must be an object")
		}
		for name, v := range fields {
			child, err := c.rule(v, depth+1)
			if err != nil {
				return nil, fmt.Errorf("property %q: %w", name, err)
			}
			r.fields[name] = field{child, quote(name), false}
		}
	}
	if req, ok := m["required"]; ok {
		names, ok := req.([]any)
		if !ok {
			return nil, errors.New("required must be a list of property names")
		}
		for _, v := range names {
			name, ok := v.(string)
			f, exists := r.fields[name]
			if !ok || f.required || !exists && r.extra == nil {
				return nil, fmt.Errorf("invalid required property %v", v)
			}
			if !exists {
				f = field{r.extra, quote(name), false}
			}
			f.required = true
			r.fields[name] = f
			r.required++
		}
	}
	if r.extra == nil {
		r.maxProperties = min(r.maxProperties, len(r.fields))
	}
	if max(r.minProperties, r.required) > r.maxProperties {
		return nil, errors.New("impossible property count")
	}
	values, enum := m["enum"]
	fixed, constant := m["const"]
	if enum || constant {
		if enum && constant {
			return nil, errors.New("cannot combine enum and const")
		}
		list, _ := values.([]any)
		if constant {
			list = []any{fixed}
		}
		var choices []*Rule
		for _, v := range list {
			switch v.(type) {
			case []any, map[string]any:
				return nil, errors.New("only scalar enum and const values are supported")
			}
			data, err := json.Marshal(v)
			if err != nil {
				return nil, err
			}
			// Verify each literal against its type, length and integer bounds.
			d := New(r)
			if d.Push(string(data)) && d.Complete() {
				choices = append(choices, &Rule{literal: string(data)})
				continue
			}
			return nil, fmt.Errorf("enum or const value %s conflicts with schema", data)
		}
		if len(list) == 0 {
			return nil, errors.New("empty enum")
		}
		r.choices = choices
	}
	return r, nil
}

func quote(s string) string {
	quoted, _ := json.Marshal(s)
	return string(quoted)
}

// Calls permits exactly one declared name followed by its arguments. A
// response alternative is available for automatic tool selection.
func Calls(tools map[string]map[string]any, response *Rule) (*Rule, error) {
	if len(tools) == 0 {
		return nil, errors.New("expected at least one function")
	}
	r := newRule(0)
	for name, params := range tools {
		if name == "" {
			return nil, errors.New("empty function name")
		}
		if params == nil {
			params = map[string]any{"type": "object"}
		}
		args, err := Compile(params)
		if err != nil {
			return nil, fmt.Errorf("function %q: %w", name, err)
		}
		if args.kinds&object == 0 || len(args.choices) > 0 {
			return nil, fmt.Errorf("function %q requires an object schema", name)
		}
		obj := *args
		obj.kinds = object
		call := newRule(object)
		call.first = "name"
		call.fields = map[string]field{
			"name":      {&Rule{literal: quote(name)}, quote("name"), true},
			"arguments": {&obj, quote("arguments"), true},
		}
		call.required, call.maxProperties = 2, 2
		r.choices = append(r.choices, call)
	}
	if response != nil {
		answer := newRule(object)
		answer.fields = map[string]field{"response": {response, quote("response"), true}}
		answer.required, answer.maxProperties = 1, 1
		r.choices = append(r.choices, answer)
	}
	return checked(r)
}
