package qwen3_5

import (
	"encoding/binary"
	"math"
	"os"
	"strconv"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// draftVocab is OLLAMA_MLX_DRAFT_VOCAB=N: the MTP head proposes only from
// token ids [0, N). Its unembed reads N rows of lm_head instead of the full
// vocabulary. Verification still uses the full head, so output does not
// change; only draft acceptance can drop. Low ids are the early BPE merges,
// the most frequent tokens.
var draftVocab = func() int {
	n, _ := strconv.Atoi(os.Getenv("OLLAMA_MLX_DRAFT_VOCAB"))
	return n
}()

// draftVocabFile is OLLAMA_MLX_DRAFT_VOCAB_FILE: little-endian int32 token
// ids, most frequent first. With it the draft head keeps the first N ids of
// the file instead of ids [0, N).
var draftVocabFile = os.Getenv("OLLAMA_MLX_DRAFT_VOCAB_FILE")

func readRank(path string, n int) []int32 {
	b, err := os.ReadFile(path)
	if err != nil || len(b) < 4*n {
		return nil
	}
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return ids
}

type draftHead struct {
	ids   *mlx.Array
	once  sync.Once
	head  *nn.QuantizedLinear
	ninf  *mlx.Array
	vocab int
	held  *mlx.Scope
}

var draftHeads sync.Map // *Model -> *draftHead

func (m *Model) draftUnembed(x *mlx.Array) *mlx.Array {
	ql, ok := m.LMHead.(*nn.QuantizedLinear)
	if draftVocab <= 0 || !ok || ql.Bias != nil || ql.GlobalScale != nil || draftVocab >= ql.Weight.Dim(0) {
		return m.Unembed(x)
	}
	v, _ := draftHeads.LoadOrStore(m, &draftHead{})
	dh := v.(*draftHead)
	dh.once.Do(func() {
		dh.held = mlx.NewScope()
		n := draftVocab
		dh.vocab = ql.Weight.Dim(0)
		sl := func(a *mlx.Array) *mlx.Array {
			if a == nil {
				return nil
			}
			return a.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		if draftVocabFile != "" {
			if rank := readRank(draftVocabFile, n); rank != nil {
				dh.ids = mlx.FromValues(rank, n)
				sl = func(a *mlx.Array) *mlx.Array {
					if a == nil {
						return nil
					}
					return mlx.Take(a, dh.ids, 0)
				}
			}
		}
		dh.head = &nn.QuantizedLinear{Weight: sl(ql.Weight), Scales: sl(ql.Scales), QBiases: sl(ql.QBiases), GroupSize: ql.GroupSize, Bits: ql.Bits, Mode: ql.Mode}
		dh.ninf = mlx.FromValue(float32(math.Inf(-1)))
		keep := []*mlx.Array{dh.head.Weight, dh.head.Scales, dh.ninf}
		if dh.ids != nil {
			keep = append(keep, dh.ids)
		}
		if dh.head.QBiases != nil {
			keep = append(keep, dh.head.QBiases)
		}
		mlx.Eval(keep...)
		dh.held.Attach(keep...)
	})
	logits := dh.head.Forward(x)
	if dh.ids != nil {
		lead := logits.Dims()
		rows := logits.Size() / draftVocab
		flat := logits.Reshape(rows, draftVocab)
		idx := mlx.BroadcastTo(dh.ids.AsType(mlx.DTypeInt32), int32(rows), int32(draftVocab))
		base := mlx.AddScalar(mlx.Zeros(logits.DType(), rows, dh.vocab), float32(math.Inf(-1)))
		lead[len(lead)-1] = dh.vocab
		return base.PutAlongAxis(idx, flat, -1).Reshape(lead...)
	}
	last := logits.NumDims() - 1
	return mlx.Pad(logits, []int{last}, []int{0}, []int{dh.vocab - draftVocab}, dh.ninf.AsType(logits.DType()), "constant")
}

// DraftLogits is the draft head for an external drafter such as DFlash2.
func (m *Model) DraftLogits(x *mlx.Array) *mlx.Array { return m.draftUnembed(x) }
