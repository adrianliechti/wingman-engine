package mistral

import (
	"fmt"
	"strings"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// Recipient sees individual Tekken tokens, so ordinary text spelling
// "[TOOL_CALLS]" cannot open an invocation. A second call or EOS ends it.
type Recipient struct {
	Thinking, Tools bool
	calling, args   bool
	name, body      strings.Builder
}

func (r *Recipient) Push(piece string) (bool, *model.ToolCall, error) {
	if piece == "[THINK]" || piece == "[/THINK]" {
		if r.calling {
			return false, nil, fmt.Errorf("interrupted Mistral function call")
		}
		r.Thinking = piece == "[THINK]"
		return false, nil, nil
	}
	if r.Thinking || !r.Tools {
		return !r.Thinking, nil, nil
	}
	if piece == "[TOOL_CALLS]" || piece == "</s>" {
		var call *model.ToolCall
		if r.calling {
			call = &model.ToolCall{Name: r.name.String(), Arguments: []byte(r.body.String())}
			if !r.args || !call.Valid() {
				return false, nil, fmt.Errorf("invalid Mistral function call")
			}
		}
		r.calling, r.args = piece == "[TOOL_CALLS]", false
		r.name.Reset()
		r.body.Reset()
		return false, call, nil
	}
	if !r.calling {
		return true, nil, nil
	}
	switch {
	case piece == "[ARGS]" && !r.args:
		r.args = true
	case r.args:
		r.body.WriteString(piece)
	default:
		r.name.WriteString(piece)
	}
	return false, nil, nil
}
