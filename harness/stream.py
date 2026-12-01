"""One streamed completion against a running head, read the way the runner
reports it.

Shared by ask.py and ask_many.py. Tokens are the runner's own count, the
EvalCount on the final line, not the number of lines that arrived: the final
line carries the counts and no text, so counting lines reported 65 tokens for
64. The first token is timed at the first line with text in it.
"""
import json
import subprocess
import time


def options(tokens, temperature, seed):
    """The sampling options every request sends, echoed into every result so a
    run says how it was sampled rather than leaving it to the script."""
    return {"num_predict": tokens, "temperature": temperature, "seed": seed}


def complete(url, prompt, opts, timeout):
    body = json.dumps({"Prompt": prompt, "Options": opts})
    t0 = time.time()
    first, chunks, text = None, 0, []
    final, error = None, None
    proc = subprocess.Popen(
        ["curl", "-sN", "--max-time", str(timeout), "-X", "POST", url + "/v1/completions",
         "-H", "Content-Type: application/json", "-d", body],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("Error"):
            error = msg["Error"]
        if msg.get("Done"):
            final = msg
            continue
        content = msg.get("Content", "")
        if content:
            chunks += 1
            text.append(content)
            if first is None:
                first = time.time() - t0
    proc.wait()
    dt = time.time() - t0

    # The runner's count where it sent one. Without a final line the stream was
    # cut short, and the chunks that arrived are all that can be said.
    if final is not None:
        n, counted = final.get("EvalCount", 0), "eval_count"
    else:
        n, counted = chunks, "stream"
    return {
        "tokens": n,
        "counted_from": counted,
        "prompt_tokens": final.get("PromptEvalCount") if final else None,
        "done_reason": final.get("DoneReason") if final else None,
        "seconds": round(dt, 3),
        "ttft_s": round(first, 3) if first is not None else None,
        "decode_tok_s": round((n - 1) / (dt - first), 2) if first and dt > first and n > 1 else None,
        "tok_s": round(n / dt, 2) if dt > 0 else 0,
        "text": "".join(text),
        "error": error if error is None else str(error),
        "curl_exit": proc.returncode,
        "options": opts,
    }
