package mlxrunner

import (
	"os"
	"sync"
)

// turnSnapshots is OLLAMA_MLX_TURN_SNAPSHOTS=1: also snapshot at the start of
// the last two chat turns. A follow-up in a chat client changes the previous
// user message (a date stamp, an attachment) or appends after it, so its
// prompt diverges inside the last turns. Without a saved state there, a
// hybrid model restores to the last 8192-token mark and reads up to 8k
// tokens again (12.5 s on a 139k chat, M5 Ultra, 2026-11-27).
var turnSnapshots = os.Getenv("OLLAMA_MLX_TURN_SNAPSHOTS") == "1"

var (
	turnMarkerOnce sync.Once
	turnMarkers    map[int32]bool
)

func (r *Runner) turnStartOffsets(inputs []int32) []int {
	if !turnSnapshots || r.Tokenizer == nil {
		return nil
	}
	turnMarkerOnce.Do(func() {
		turnMarkers = map[int32]bool{}
		for _, s := range []string{"<|im_start|>", "<start_of_turn>", "<|turn>"} {
			if ids := r.Tokenizer.Encode(s, false); len(ids) == 1 {
				turnMarkers[ids[0]] = true
			}
		}
	})
	var out []int
	for i := len(inputs) - 1; i > 0 && len(out) < 3; i-- {
		if turnMarkers[inputs[i]] {
			out = append(out, i)
		}
	}
	return out
}
