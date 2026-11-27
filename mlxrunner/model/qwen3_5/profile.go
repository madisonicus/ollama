package qwen3_5

import (
	"fmt"
	"log/slog"
	"os"
	"sort"
	"sync"
	"time"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_MLX_PROFILE=1 syncs the GPU after each block and sums wall time by
// block kind and forward width. Research only: the syncs slow decode.
var profileOn = os.Getenv("OLLAMA_MLX_PROFILE") == "1"

type profKey struct {
	kind string
	L    int32
}

var (
	profMu    sync.Mutex
	profSum   = map[profKey]time.Duration{}
	profCount = map[profKey]int{}
	profCalls int
)

func profMark(kind string, L int32, start time.Time, outs ...*mlx.Array) time.Time {
	if !profileOn {
		return start
	}
	mlx.Eval(outs...)
	now := time.Now()
	profMu.Lock()
	k := profKey{kind, L}
	profSum[k] += now.Sub(start)
	profCount[k]++
	profMu.Unlock()
	return now
}

func profForwardDone() {
	if !profileOn {
		return
	}
	profMu.Lock()
	defer profMu.Unlock()
	profCalls++
	if profCalls%200 != 0 {
		return
	}
	keys := make([]profKey, 0, len(profSum))
	for k := range profSum {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].L != keys[j].L {
			return keys[i].L < keys[j].L
		}
		return keys[i].kind < keys[j].kind
	})
	for _, k := range keys {
		fwd := profCount[profKey{"forward", k.L}]
		if fwd == 0 {
			fwd = 1
		}
		slog.Info("mlx profile", "L", k.L, "kind", k.kind, "ms_per_forward", fmt.Sprintf("%.3f", float64(profSum[k].Microseconds())/1000/float64(fwd)), "calls", profCount[k])
	}
	profSum = map[profKey]time.Duration{}
	profCount = map[profKey]int{}
}
