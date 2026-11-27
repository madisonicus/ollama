package mlxrunner

import "sync"

// Chat clients often change the previous user message on the next turn (a
// date stamp, attachments, retrieved context) or start a new chat with the
// same system prompt. The new prompt then diverges inside or right after an
// earlier turn. Attention caches can trim to any offset, but recurrent state
// (hybrid models such as Qwen3.5+) can only restore from a snapshot, and
// periodic snapshots fall up to prefillSnapshotInterval tokens short. A
// snapshot at the start of each of the last few turns lets those prompts
// restore almost all of their prefix.
const turnSnapshotCount = 3

var (
	turnMarkerOnce sync.Once
	turnMarkers    map[int32]bool
)

func (r *Runner) turnStartOffsets(inputs []int32) []int {
	if r.Tokenizer == nil {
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
	return lastTurnStarts(inputs, turnMarkers, turnSnapshotCount)
}

// lastTurnStarts returns the offsets of the last n turn-marker tokens, newest
// first. Offset 0 is skipped: there is nothing to restore before it.
func lastTurnStarts(inputs []int32, markers map[int32]bool, n int) []int {
	var out []int
	for i := len(inputs) - 1; i > 0 && len(out) < n; i-- {
		if markers[inputs[i]] {
			out = append(out, i)
		}
	}
	return out
}
