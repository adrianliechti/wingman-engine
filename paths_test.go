package engine

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestModelsDir(t *testing.T) {
	user := t.TempDir()
	app := filepath.Join(user, "app home")
	models := filepath.Join(user, "shared library")
	t.Setenv("HOME", user)
	for _, tc := range []struct{ home, override, want string }{
		{"", "", filepath.Join(user, ".wingman", "models")},
		{app, "", filepath.Join(app, "models")},
		{"", models, models},
		{app, models, models},
	} {
		t.Setenv("WINGMAN_HOME", tc.home)
		t.Setenv("WINGMAN_MODELS", tc.override)
		got, err := ModelsDir()
		if err != nil || got != tc.want {
			t.Fatalf("home %q models %q got %q, want %q: %v", tc.home, tc.override, got, tc.want, err)
		}
		if _, err := os.Stat(got); !os.IsNotExist(err) {
			t.Fatalf("directory lookup created %q", got)
		}
		for input, want := range map[string]string{
			"":               filepath.Join(tc.want, DefaultModel),
			"tiny":           filepath.Join(tc.want, "tiny"),
			"tiny-assistant": filepath.Join(tc.want, "tiny-assistant"),
			".":              ".",
			"..":             "..",
			"/":              "/",
			"./tiny":         "./tiny",
			"fixtures/tiny":  "fixtures/tiny",
			user:             user,
		} {
			if resolved, err := ModelPath(input); err != nil || resolved != want {
				t.Errorf("ModelPath(%q) = %q, want %q: %v", input, resolved, want, err)
			}
		}
	}
}

func TestModelsDirWithoutHome(t *testing.T) {
	t.Setenv("HOME", "")
	t.Setenv("WINGMAN_HOME", "")
	t.Setenv("WINGMAN_MODELS", "")
	if _, err := ModelsDir(); err == nil {
		t.Fatal("expected an error without a home or override")
	}
	if got, err := ModelPath("./snapshot"); err != nil || got != "./snapshot" {
		t.Fatalf("explicit path should work without a home: %q, %v", got, err)
	}
	for _, key := range []string{"WINGMAN_HOME", "WINGMAN_MODELS"} {
		t.Setenv(key, "/data/wingman")
		want := "/data/wingman/models"
		if key == "WINGMAN_MODELS" {
			want = "/data/wingman"
		}
		if got, err := ModelsDir(); err != nil || got != want {
			t.Fatalf("%s: got %q, want %q: %v", key, got, want, err)
		}
	}
}

func TestSharedSnapshot(t *testing.T) {
	t.Setenv("WINGMAN_HOME", filepath.Join(t.TempDir(), "unused"))
	dir := t.TempDir()
	t.Setenv("WINGMAN_MODELS", dir)
	for _, name := range []string{"", "tiny"} {
		path, err := ModelPath(name)
		if err != nil {
			t.Fatal(err)
		}
		if err = testmodel.Write(path); err != nil {
			t.Fatal(err)
		}
		if report, err := Inspect(name); err != nil || !report.Supported {
			t.Fatal(report, err)
		}
		m, err := Open(name, Options{})
		if err != nil {
			t.Fatal(err)
		}
		answer, _, err := collect(m, Request{Messages: []Message{{Role: "user", Text: "hello"}}})
		m.Close()
		if err != nil || answer != "OK" {
			t.Fatal(answer, err)
		}
	}
}

func TestSharedWeights(t *testing.T) {
	user := t.TempDir()
	t.Setenv("HOME", user)
	t.Setenv("WINGMAN_MODELS", t.TempDir())
	if err := testmodel.Random(filepath.Join(os.Getenv("WINGMAN_MODELS"), "tiny")); err != nil {
		t.Fatal(err)
	}
	for _, home := range []string{"", filepath.Join(user, "app home")} {
		t.Setenv("WINGMAN_HOME", home)
		if home == "" {
			home = filepath.Join(user, ".wingman")
		}
		dir, err := WeightsDir()
		if err != nil || dir != filepath.Join(home, "cache", "weights") {
			t.Fatalf("weights path %q, %v", dir, err)
		}
		for _, cache := range []string{"-", t.TempDir(), ""} {
			e, err := Open("tiny", Options{Bits: 4, CacheDir: cache})
			if err != nil {
				t.Fatal(err)
			}
			e.Close()
			if cache != "" {
				if _, err := os.Stat(dir); !os.IsNotExist(err) {
					t.Fatalf("cache %q unexpectedly wrote into %q", cache, dir)
				}
				if cache == "-" {
					continue
				}
			} else {
				cache = dir
			}
			if files, err := os.ReadDir(cache); err != nil || len(files) == 0 {
				t.Fatalf("missing packed weights in %q: %v", cache, err)
			}
		}
	}
}
