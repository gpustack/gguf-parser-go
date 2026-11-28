package gguf_parser

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// readerKeyExemption is a key a reader reads that no key-type table covers,
// with the pin that proves it is safe: "refused" when validateMetadata refuses
// the mistyped value, "guarded" when the reader checks the type before it
// reads. TestReaderKeyExemptionsHold proves every pin; the source-reading test
// accepts a read only when its key is tabled or exempted here.
type readerKeyExemption struct {
	pin   string
	wrong GGUFMetadataValueType
}

var _GGUFReaderKeyExemptions = map[string]readerKeyExemption{
	// validateMetadata's string, numeric and array loops, and readShard's alignment check.
	"general.type":                       {"refused", GGUFMetadataValueTypeUint32},
	"general.architecture":               {"refused", GGUFMetadataValueTypeUint32},
	"general.name":                       {"refused", GGUFMetadataValueTypeUint32},
	"controlvector.model_hint":           {"refused", GGUFMetadataValueTypeUint32},
	"general.alignment":                  {"refused", GGUFMetadataValueTypeString},
	"general.file_type":                  {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.model":               {"refused", GGUFMetadataValueTypeUint32},
	"tokenizer.ggml.tokens":              {"refused", GGUFMetadataValueTypeUint32},
	"tokenizer.ggml.merges":              {"refused", GGUFMetadataValueTypeUint32},
	"tokenizer.ggml.added_tokens":        {"refused", GGUFMetadataValueTypeUint32},
	"tokenizer.ggml.bos_token_id":        {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.eos_token_id":        {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.eot_token_id":        {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.eom_token_id":        {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.unknown_token_id":    {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.separator_token_id":  {"refused", GGUFMetadataValueTypeString},
	"tokenizer.ggml.padding_token_id":    {"refused", GGUFMetadataValueTypeString},
	"clip.has_vision_encoder":            {"refused", GGUFMetadataValueTypeUint32},
	"clip.vision.image_size":             {"refused", GGUFMetadataValueTypeString},
	"clip.vision.patch_size":             {"refused", GGUFMetadataValueTypeString},
	"clip.vision.projector.scale_factor": {"refused", GGUFMetadataValueTypeString},
	// The reader checks the type before it reads.
	"general.quantization_version": {"guarded", GGUFMetadataValueTypeString},
	"general.author":               {"guarded", GGUFMetadataValueTypeUint32},
	"general.url":                  {"guarded", GGUFMetadataValueTypeUint32},
	"general.description":          {"guarded", GGUFMetadataValueTypeUint32},
	"general.license":              {"guarded", GGUFMetadataValueTypeUint32},
	"<arch>.decision.type":         {"guarded", GGUFMetadataValueTypeUint32},
}

// TestArchitectureReaderKeysAreValidated reads the package source and requires
// every metadata key a reader looks up to be validated at parse time: through a
// key-type table, or through an exemption that TestReaderKeyExemptionsHold
// proves. A read is an element of a MetadataKV.Index list, an index into a map
// that holds such a result, a call to MetadataKV.Get, or the same through an
// alias of the metadata or a helper that receives the map. Every function of
// every non-generated file is scanned. A key added to a reader without a table
// entry or an exemption fails here, instead of panicking on a mistyped file,
// and a table entry no reader reads fails here as over-rejection.
func TestArchitectureReaderKeysAreValidated(t *testing.T) {
	fset := token.NewFileSet()
	files := parsePackage(t, fset)

	// Package-level string constants and string lists, by name.
	consts, lists := map[string]ast.Expr{}, map[string]*ast.CompositeLit{}
	for _, file := range files {
		for _, decl := range file.Decls {
			gen, ok := decl.(*ast.GenDecl)
			if !ok {
				continue
			}
			for _, spec := range gen.Specs {
				s, ok := spec.(*ast.ValueSpec)
				if !ok {
					continue
				}
				for i, name := range s.Names {
					if i >= len(s.Values) {
						continue
					}
					if cl, ok := s.Values[i].(*ast.CompositeLit); ok {
						lists[name.Name] = cl
					} else {
						consts[name.Name] = s.Values[i]
					}
				}
			}
		}
	}

	// rangeLists maps a loop variable to the package-level list it ranges over.
	rangeLists := map[string]string{}
	for _, file := range files {
		ast.Inspect(file, func(n ast.Node) bool {
			r, ok := n.(*ast.RangeStmt)
			if !ok || r.Tok != token.DEFINE {
				return true
			}
			list, ok := r.X.(*ast.Ident)
			if !ok {
				return true
			}
			if _, isList := lists[list.Name]; !isList {
				return true
			}
			for _, id := range []*ast.Ident{keyIdent(r.Key), keyIdent(r.Value)} {
				if id != nil && id.Name != "_" {
					rangeLists[id.Name] = list.Name
				}
			}
			return true
		})
	}

	// resolve turns an expression into the key it denotes: a string literal, a
	// name bound in fn or at package level, or a concatenation of those. The
	// parameter arch, and the architecture a reader was dispatched with, denote
	// the placeholder "<arch>".
	var resolve func(expr ast.Expr, fn ast.Node) (string, bool)
	resolve = func(expr ast.Expr, fn ast.Node) (string, bool) {
		switch e := expr.(type) {
		case *ast.BasicLit:
			if e.Kind == token.STRING {
				return strings.Trim(e.Value, `"`), true
			}
		case *ast.Ident:
			if e.Name == "arch" {
				return "<arch>", true
			}
			var found ast.Expr
			ast.Inspect(fn, func(n ast.Node) bool {
				switch d := n.(type) {
				case *ast.AssignStmt:
					for i, lhs := range d.Lhs {
						if id, ok := lhs.(*ast.Ident); ok && id.Name == e.Name && i < len(d.Rhs) {
							found = d.Rhs[i]
						}
					}
				case *ast.GenDecl:
					for _, spec := range d.Specs {
						vs, ok := spec.(*ast.ValueSpec)
						if !ok {
							continue
						}
						for i, name := range vs.Names {
							if name.Name == e.Name && i < len(vs.Values) {
								found = vs.Values[i]
							}
						}
					}
				}
				return true
			})
			if found == nil {
				found = consts[e.Name]
			}
			if found != nil {
				return resolve(found, fn)
			}
		case *ast.BinaryExpr:
			if e.Op == token.ADD {
				lhs, ok := resolve(e.X, fn)
				if !ok {
					return "", false
				}
				rhs, ok := resolve(e.Y, fn)
				return lhs + rhs, ok
			}
		case *ast.ParenExpr:
			return resolve(e.X, fn)
		case *ast.SelectorExpr:
			if x, ok := e.X.(*ast.Ident); ok && x.Name == "a" && e.Sel.Name == "Architecture" {
				return "<arch>", true
			}
		}
		return "", false
	}

	isMetadata := func(expr ast.Expr) bool {
		sel, ok := expr.(*ast.SelectorExpr)
		return ok && sel.Sel.Name == "MetadataKV"
	}

	// funcs indexes every named function and method of the package.
	funcs := map[string]*ast.FuncDecl{}
	for _, file := range files {
		for _, decl := range file.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Body != nil {
				funcs[fn.Name.Name] = fn
			}
		}
	}

	// Pass one: per function, the names that hold the metadata or one of its
	// Index results. validateMetadata and readShard are the checks themselves.
	lookups := map[string]map[string]bool{}
	for name, fn := range funcs {
		lookup := map[string]bool{}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			as, ok := n.(*ast.AssignStmt)
			if !ok {
				return true
			}
			for i, rhs := range as.Rhs {
				if i >= len(as.Lhs) || (!isMetadata(rhs) && !isLookupCall(rhs)) {
					continue
				}
				if id, ok := as.Lhs[i].(*ast.Ident); ok {
					lookup[id.Name] = true
				}
			}
			return true
		})
		lookups[name] = lookup
	}

	// Pass two: the parameter positions that a caller fills with the metadata,
	// a lookup map, or an alias of either, so a helper's reads are seen one
	// call deep.
	lookupParams := map[string]map[int]bool{}
	for caller, fn := range funcs {
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			var name string
			switch fun := call.Fun.(type) {
			case *ast.Ident:
				name = fun.Name
			case *ast.SelectorExpr:
				name = fun.Sel.Name
			}
			if _, isFunc := funcs[name]; !isFunc {
				return true
			}
			for i, arg := range call.Args {
				id, isIdent := arg.(*ast.Ident)
				if isMetadata(arg) || isLookupCall(arg) || (isIdent && lookups[caller][id.Name]) {
					if lookupParams[name] == nil {
						lookupParams[name] = map[int]bool{}
					}
					lookupParams[name][i] = true
				}
			}
			return true
		})
	}

	// Pass three: the keys each reader reads.
	readers := map[string][]string{}
	for name, fn := range funcs {
		if name == "validateMetadata" || name == "readShard" {
			continue
		}
		lookup := map[string]bool{}
		for k := range lookups[name] {
			lookup[k] = true
		}
		if params := lookupParams[name]; params != nil && fn.Type.Params != nil {
			for i, field := range fn.Type.Params.List {
				if params[i] {
					for _, id := range field.Names {
						lookup[id.Name] = true
					}
				}
			}
		}

		var keys []string
		read := func(expr ast.Expr) {
			if key, ok := resolve(expr, fn.Body); ok {
				keys = append(keys, key)
				return
			}
			if id, ok := expr.(*ast.Ident); ok {
				if list, ok := rangeLists[id.Name]; ok {
					for _, elt := range lists[list].Elts {
						key, ok := resolve(elt, fn.Body)
						require.True(t, ok, "%s ranges over %s with a non-string element", name, list)
						keys = append(keys, key)
					}
					return
				}
			}
			t.Fatalf("%s reads a key this test cannot resolve (%s); bind the key to a constant it can read",
				name, types.ExprString(expr))
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			switch e := n.(type) {
			case *ast.IndexExpr:
				if id, ok := e.X.(*ast.Ident); ok && lookup[id.Name] {
					read(e.Index)
				}
			case *ast.CallExpr:
				sel, ok := e.Fun.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				receiverIsLookup := false
				if id, ok := sel.X.(*ast.Ident); ok && lookup[id.Name] {
					receiverIsLookup = true
				}
				if !receiverIsLookup && !isMetadata(sel.X) {
					return true
				}
				switch sel.Sel.Name {
				case "Get":
					if len(e.Args) == 1 {
						read(e.Args[0])
					}
				case "Index":
					// Every key the list asks for counts as read.
					if len(e.Args) == 1 {
						for _, elt := range listElements(e.Args[0], lists) {
							read(elt)
						}
					}
				}
			case *ast.RangeStmt:
				if isMetadata(e.X) || (keyIdent(e.X) != nil && lookup[keyIdent(e.X).Name]) {
					t.Fatalf("%s ranges over the metadata; read through Get or Index so this test can see the keys", name)
				}
			}
			return true
		})
		if len(keys) > 0 {
			readers[name] = keys
		}
	}

	tabled := func(key string) bool {
		if suffix, ok := strings.CutPrefix(key, "<arch>."); ok {
			_, found := _GGUFTransformerKeyTypeSpecs[suffix]
			return found
		}
		_, inClip := _GGUFClipKeyTypeSpecs[key]
		_, inAdapter := _GGUFAdapterKeyTypeSpecs[key]
		return inClip || inAdapter
	}

	// Every read is tabled or exempted.
	var readSuffixes map[string]bool
	for reader, keys := range readers {
		for _, key := range keys {
			if !tabled(key) {
				if _, exempt := _GGUFReaderKeyExemptions[key]; !exempt {
					t.Errorf("%s reads %q, which no key-type table or exemption covers", reader, key)
				}
			}
			if suffix, ok := strings.CutPrefix(key, "<arch>."); ok {
				if readSuffixes == nil {
					readSuffixes = map[string]bool{}
				}
				readSuffixes[suffix] = true
			}
		}
	}
	// Every transformer table entry is read somewhere, so none refuses a key
	// no reader consumes.
	for suffix := range _GGUFTransformerKeyTypeSpecs {
		if !readSuffixes[suffix] {
			t.Errorf("table entry %q is read by no reader; it refuses types for a key nothing consumes", suffix)
		}
	}
	// The three readers must still be found; a refactor must not empty one.
	for _, reader := range []string{"transformerArchitecture", "clipArchitecture", "adapterArchitecture", "Tokenizer", "Metadata"} {
		require.Contains(t, readers, reader, "no metadata read found in %s", reader)
	}
	require.True(t, slices.Contains(readers["transformerArchitecture"], "<arch>."+kvContextLength))
	// The loop over the projector type keys must stay inside the table too.
	for _, elt := range lists["_GGUFClipProjectorTypeKeys"].Elts {
		key, ok := resolve(elt, files[0])
		require.True(t, ok)
		require.Contains(t, _GGUFClipKeyTypeSpecs, key)
	}
}

// TestReaderKeyExemptionsHold proves every exemption: a refused key fails the
// parse on a mistyped value, and a guarded key parses and lets every reader
// run without a panic.
func TestReaderKeyExemptionsHold(t *testing.T) {
	for key, ex := range _GGUFReaderKeyExemptions {
		t.Run(key, func(t *testing.T) {
			concrete := strings.ReplaceAll(key, "<arch>", "llama")
			base := []GGUFMetadataKV{{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "llama"}}
			if strings.HasPrefix(concrete, "clip.") {
				base = []GGUFMetadataKV{
					{Key: "general.architecture", ValueType: GGUFMetadataValueTypeString, Value: "clip"},
					{Key: "clip.projector_type", ValueType: GGUFMetadataValueTypeString, Value: "mlp"},
				}
			}
			kv := GGUFMetadataKV{Key: concrete, ValueType: ex.wrong}
			switch ex.wrong {
			case GGUFMetadataValueTypeString:
				kv.Value = "x"
			case GGUFMetadataValueTypeUint32:
				kv.Value = uint32(1)
			}
			f, err := ParseGGUFFile(writeProjectorGGUF(t, append(base, kv)))
			switch ex.pin {
			case "refused":
				require.Error(t, err, "%q mistyped must fail the parse", concrete)
				assert.Contains(t, err.Error(), concrete)
			case "guarded":
				require.NoError(t, err, "%q mistyped must parse; the reader guards it", concrete)
				assert.NotPanics(t, func() { f.Architecture() })
				assert.NotPanics(t, func() { f.Metadata() })
				assert.NotPanics(t, func() { f.Tokenizer() })
				assert.NotPanics(t, func() { f.EstimateLLaMACppRun() })
			default:
				t.Fatalf("unknown pin %q", ex.pin)
			}
		})
	}
}

// parsePackage parses every non-generated source file of the package.
func parsePackage(t *testing.T, fset *token.FileSet) []*ast.File {
	t.Helper()
	paths, err := filepath.Glob("*.go")
	require.NoError(t, err)
	files := make([]*ast.File, 0, len(paths))
	for _, path := range paths {
		if strings.HasSuffix(path, "_test.go") || strings.HasPrefix(path, "gen.") || strings.HasPrefix(path, "zz_generated.") {
			continue
		}
		file, err := parser.ParseFile(fset, path, nil, 0)
		require.NoError(t, err)
		files = append(files, file)
	}
	require.NotEmpty(t, files)
	return files
}

// listElements returns the expressions a key list holds: a composite literal, a
// package-level list, or an append of either.
func listElements(expr ast.Expr, lists map[string]*ast.CompositeLit) []ast.Expr {
	switch e := expr.(type) {
	case *ast.CompositeLit:
		return e.Elts
	case *ast.Ident:
		if list, ok := lists[e.Name]; ok {
			return list.Elts
		}
	case *ast.CallExpr:
		if id, ok := e.Fun.(*ast.Ident); ok && id.Name == "append" {
			var out []ast.Expr
			for _, arg := range e.Args {
				out = append(out, listElements(arg, lists)...)
			}
			return out
		}
	}
	return nil
}

// isLookupCall reports whether the expression calls Index on the metadata.
func isLookupCall(expr ast.Expr) bool {
	call, ok := expr.(*ast.CallExpr)
	if !ok {
		return false
	}
	sel, ok := call.Fun.(*ast.SelectorExpr)
	return ok && sel.Sel.Name == "Index" && isMetadataSelector(sel.X)
}

func isMetadataSelector(expr ast.Expr) bool {
	sel, ok := expr.(*ast.SelectorExpr)
	return ok && sel.Sel.Name == "MetadataKV"
}

// keyIdent returns the identifier a range clause binds, or nil.
func keyIdent(expr ast.Expr) *ast.Ident {
	id, _ := expr.(*ast.Ident)
	return id
}
