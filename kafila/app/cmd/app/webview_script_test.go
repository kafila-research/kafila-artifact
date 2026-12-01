//go:build windows || darwin

package main

import (
	"strings"
	"testing"
)

// The window leaves the page's history to the page's router, both as pages
// load and when the menu bar opens a screen.
func TestTheWindowLeavesHistoryToThePage(t *testing.T) {
	for name, script := range map[string]string{
		"page":     pageScript("t0ken"),
		"navigate": navigateScript("/settings"),
	} {
		for _, meddling := range []string{"pushState", "replaceState", "popstate"} {
			if strings.Contains(script, meddling) {
				t.Errorf("the %s script touches history (%s)", name, meddling)
			}
		}
	}
	if !strings.Contains(navigateScript("/settings"), `window.kafilaNavigate("/settings")`) {
		t.Error("the menu bar does not open screens through the page's router")
	}
	if !strings.Contains(pageScript("t0ken"), "token=t0ken") {
		t.Error("the page is not given its token")
	}
}
