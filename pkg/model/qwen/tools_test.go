package qwen

import "testing"

func TestParseToolCall(t *testing.T) {
	body := "\n<function=edit>\n<parameter=file_path>\npaths.go\n</parameter>\n" +
		"<parameter=code>\n\tif a < b {\n\t\treturn 42\n\t}\n\n</parameter>\n</function>\n"
	name, args, ok := ParseToolCall(body)
	if !ok || name != "edit" || len(args) != 2 || args["file_path"] != "paths.go" || args["code"] != "\tif a < b {\n\t\treturn 42\n\t}\n" {
		t.Fatalf("name %q arguments %q, ok %v", name, args, ok)
	}
	if _, args, ok := ParseToolCall("<function=status>\r\n</function>"); !ok || len(args) != 0 {
		t.Fatal("zero-argument call")
	}
	for _, bad := range []string{
		"<function=></function>",
		"<function=read><parameter=>x</parameter></function>",
		"<function=read><parameter=x>y</function>",
		"<function=read><parameter=x>y</parameter>",
		"<function=read><parameter=x>a</parameter><parameter=x>b</parameter></function>",
		"<function=read><parameter=x><parameter=y>1</parameter></function>",
		"<function=read></function><function=exec></function>",
		"outside <function=read></function>",
	} {
		if _, _, ok := ParseToolCall(bad); ok {
			t.Errorf("accepted %q", bad)
		}
	}
}
