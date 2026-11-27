package mlxrunner

import (
	"fmt"
	"log/slog"
	"os"
	"sync"
)

// altStatsOn is OLLAMA_MLX_ALT_STATS=1: at each rejected draft position, count
// how often the target's token was the draft's second choice. Research only.
var altStatsOn = os.Getenv("OLLAMA_MLX_ALT_STATS") == "1"

type altCounter struct {
	mu          sync.Mutex
	rejects     [8]int
	hits        [8]int
	total, hitN int
}

var altStats altCounter

func (a *altCounter) observe(pos int, hit bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	p := min(pos, 7)
	a.rejects[p]++
	a.total++
	if hit {
		a.hits[p]++
		a.hitN++
	}
	if a.total%500 == 0 {
		s := ""
		for i := range 8 {
			if a.rejects[i] > 0 {
				s += fmt.Sprintf("%d:%d/%d ", i+1, a.hits[i], a.rejects[i])
			}
		}
		slog.Info("draft second choice at rejection", "hit_rate", fmt.Sprintf("%.2f", float64(a.hitN)/float64(a.total)), "by_position", s)
	}
}
