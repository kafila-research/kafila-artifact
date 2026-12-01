/** Three dots that take turns, for something under way. */
export function Ellipsis() {
  return (
    <span aria-hidden>
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="animate-[typing_1.4s_infinite]"
          style={{ animationDelay: `${i * 0.2}s` }}
        >
          .
        </span>
      ))}
    </span>
  );
}
