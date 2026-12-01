import { describe, expect, it } from "vitest";
import { normalizeMath } from "./math";

describe("normalizeMath", () => {
  it("renders the single-dollar maths the alpha showed raw", () => {
    expect(normalizeMath("where $\\Delta x$ is the uncertainty in position")).toBe(
      "where $$\\Delta x$$ is the uncertainty in position",
    );
    expect(
      normalizeMath("$\\hbar$ is the reduced Planck constant ($\\hbar \\approx 1.05 \\times 10^{-34}$)"),
    ).toBe("$$\\hbar$$ is the reduced Planck constant ($$\\hbar \\approx 1.05 \\times 10^{-34}$$)");
    expect(normalizeMath("| Principle | $\\Delta x \\cdot \\Delta p \\geq \\hbar/2$ |")).toBe(
      "| Principle | $$\\Delta x \\cdot \\Delta p \\geq \\hbar/2$$ |",
    );
    expect(normalizeMath("a variable $x$ and $x^2 + 1$")).toBe("a variable $$x$$ and $$x^2 + 1$$");
  });

  it("reads LaTeX delimiters", () => {
    expect(normalizeMath("so \\(E = mc^2\\) holds")).toBe("so $$E = mc^2$$ holds");
    expect(normalizeMath("Then\n\\[\n\\Delta x \\Delta p \\geq \\frac{\\hbar}{2}\n\\]\nfollows.")).toBe(
      "Then\n\n$$\n\\Delta x \\Delta p \\geq \\frac{\\hbar}{2}\n$$\n\nfollows.",
    );
  });

  it("leaves money, display maths and code alone", () => {
    for (const text of [
      "It costs $5 or $10 a month.",
      "between $20 and $30",
      "Prices: $5.99, then $ 4",
      "$$\n\\Delta x \\geq 0\n$$",
      "inline $$a^2$$ already",
      "run `echo $HOME $PATH` first",
      "```sh\nexport A=$x$\necho $A$\n```",
      "no maths here",
    ]) {
      expect(normalizeMath(text)).toBe(text);
    }
  });

  it("does not take a word between two prices for maths", () => {
    expect(normalizeMath("from $5 to more than $10")).toBe("from $5 to more than $10");
  });
});
