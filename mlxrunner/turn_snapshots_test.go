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
