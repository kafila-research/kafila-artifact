package launch

import "strings"

// quotePowerShellString quotes s as a single-quoted PowerShell string, in
// which a quote is escaped by doubling it.
func quotePowerShellString(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "''") + "'"
}
