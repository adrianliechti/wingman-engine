package tokenizer

import "regexp"

// GPT-2 groups consecutive digits and recognizes only lowercase contractions.
var gpt2Split = withSpaces(regexp.MustCompile(`^(?:'s|'t|'re|'ve|'m|'ll|'d| ?\pL+| ?\pN+| ?[^` + space + `\pL\pN]+)`))

// LoadWhisper reads a multilingual tokenizer.json with GPT-2 splitting.
func LoadWhisper(file string, size int) (*BPE, error) { return load(file, size, whisperBPE) }
