package mlxrunner

import (
	"slices"
	"testing"
)

func TestLastTurnStarts(t *testing.T) {
	const m = 7
	markers := map[int32]bool{m: true}
	inputs := []int32{m, 1, 2, m, 3, 4, m, 5, m, 6}
	if got := lastTurnStarts(inputs, markers, 3); !slices.Equal(got, []int{8, 6, 3}) {
		t.Fatalf("got %v", got)
	}
	if got := lastTurnStarts(inputs, markers, 10); !slices.Equal(got, []int{8, 6, 3}) {
		t.Fatalf("offset 0 must be skipped, got %v", got)
	}
	if got := lastTurnStarts([]int32{1, 2, 3}, markers, 3); got != nil {
		t.Fatalf("got %v", got)
	}
}

// TestScenarioEditedPreviousTurn is the chat-client case behind turn
// snapshots: the follow-up prompt keeps the history but changes the end of
// the previous user message (a date stamp that only the newest message
// carries). The prompt diverges inside the previous turn, so a hybrid model
// can resume only from a snapshot at or before that point. With periodic
// snapshots alone it falls back to the last interval mark; with turn-start
// snapshots it resumes at the start of the edited turn.
func TestScenarioEditedPreviousTurn(t *testing.T) {
	const marker = int32(-1) // a turn-start token; tokenStream only hands out positive ids
	markers := map[int32]bool{marker: true}

	run := func(withTurns bool) (matched, cached, turnStart int) {
		logs := captureWarns(t)
		e := newHybridEnv()
		ts := &tokenStream{}
		begins := &beginLog{t: t, logs: logs}

		request := func(inputs, generated []int32) {
			pc := e.pc
			session := pc.begin(inputs, nil)
			offsets := periodic(len(inputs))
			if withTurns {
				offsets = append(offsets, lastTurnStarts(inputs, markers, turnSnapshotCount)...)
			}
			session.schedulePrefillSnapshots(offsets)
			seed := len(inputs) - 1
			if base := pc.minCacheOffset(); base < seed {
				feedAll(pc.caches, inputs[base:seed])
			}
			session.attachPrefillSnapshots()
			session.outputs = generated
			feedAll(pc.caches, inputs[seed:])
			feedAll(pc.caches, generated[:len(generated)-1])
			session.close()
		}

		history := slices.Concat([]int32{marker}, ts.fresh(23), []int32{marker}, ts.fresh(9))
		turnStart = len(history) // the previous user turn starts here
		question := ts.fresh(3)
		stamp := ts.fresh(12)
		answerStart := []int32{marker}
		first := slices.Concat(history, []int32{marker}, question, stamp, answerStart)
		gen := ts.fresh(6)
		request(first, gen)
		begins.next()

		second := slices.Concat(history, []int32{marker}, question, answerStart, gen, []int32{marker}, ts.fresh(4), ts.fresh(3), answerStart)
		request(second, ts.fresh(4))
		_, matched, cached, _ = begins.next()
		return matched, cached, turnStart
	}

	matched, cached, turnStart := run(false)
	t.Logf("periodic only: matched=%d cached=%d turn start=%d", matched, cached, turnStart)
	if cached >= turnStart-1 {
		t.Fatalf("periodic only: cached=%d, expected a fallback below the turn start %d (matched=%d)", cached, turnStart, matched)
	}
	matched, cached, turnStart = run(true)
	t.Logf("with turn snapshots: matched=%d cached=%d turn start=%d", matched, cached, turnStart)
	// The capture lands draftLookahead (1) token before the turn start.
	if cached < turnStart-1 {
		t.Fatalf("with turn snapshots: cached=%d, want the turn start %d less one (matched=%d)", cached, turnStart, matched)
	}
}
