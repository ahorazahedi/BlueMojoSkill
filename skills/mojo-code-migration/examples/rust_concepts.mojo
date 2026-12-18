# BlueMojoSkill example: Rust idioms (enum, Result, trait, Option, move/borrow) in current Mojo
# Skill: mojo-code-migration
# Status: verified
# Verified-on: x86-64 Linux CPU, Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-code-migration/examples/rust_concepts.mojo
from std.testing import assert_equal, assert_true


# Rust: enum Shape { Empty, Rect(i64, i64), Circle(f64) }
union Shape(Copyable):
    case empty()
    case rect(Int, Int)
    case circle(Float64)


# Rust: trait Area { fn area(&self) -> f64; }  +  impl Area for Shape
trait HasArea:
    def area(self) -> Float64:
        ...


struct Sized2D(HasArea, Copyable):
    var shape: Shape

    def __init__(out self, var shape: Shape):
        self.shape = shape^

    def area(self) -> Float64:
        match self.shape:
            case .rect(w, h):
                return Float64(w * h)
            case .circle(r):
                return 3.0 * r * r
            case .empty():
                return 0.0


def total_area[T: HasArea](items: List[T]) -> Float64:  # Rust: fn f<T: Area>(..)
    var s: Float64 = 0
    for it in items:
        s += it.area()
    return s


# Rust: enum ParseError { Empty, Negative(i64) } ; Result<i64, ParseError>
enum ParseErrorKind(Writable):
    case empty
    case negative


@fieldwise_init
struct ParseError(Writable):
    var kind: ParseErrorKind
    var value: Int


def parse_positive(text: String) raises ParseError -> Int:
    if text.byte_length() == 0:
        raise ParseError(ParseErrorKind.empty, 0)
    var v: Int
    try:
        v = Int(text)
    except:
        raise ParseError(ParseErrorKind.empty, 0)
    if v < 0:
        raise ParseError(ParseErrorKind.negative, v)
    return v


# Rust: fn first_even(v: &[i64]) -> Option<i64>
def first_even(v: List[Int]) -> Optional[Int]:
    for x in v:
        if x % 2 == 0:
            return x
    return None


# Rust: fn push_one(v: &mut Vec<i64>)   /   fn consume(v: Vec<i64>) -> usize
def push_one(mut v: List[Int]):
    v.append(1)


def consume(var v: List[Int]) -> Int:
    return len(v)


def main() raises:
    var items: List[Sized2D] = [
        Sized2D(Shape.rect(2, 3)),
        Sized2D(Shape.circle(1.0)),
        Sized2D(Shape.empty()),
    ]
    assert_equal(total_area(items), 9.0)

    assert_equal(parse_positive("42"), 42)
    var bad_value = 0
    var was_negative = False
    try:
        _ = parse_positive("-5")
    except e:  # e is a ParseError, not Error: the try body raises only that
        bad_value = e.value
        match e.kind:
            case .negative:
                was_negative = True
            case .empty:
                pass
    assert_equal(bad_value, -5)
    assert_true(was_negative)

    guard case .some(x) = first_even([3, 5, 8, 9]) else:
        raise Error("no even number")
    assert_equal(x, 8)

    var v: List[Int] = [7]
    push_one(v)                     # &mut borrow: `mut` argument
    assert_equal(consume(v^), 2)    # move: `^` (v is unusable afterwards)

    # Rust iterator chain .iter().filter().map().sum()  -> comprehension + loop
    var sq = [i * i for i in range(10) if i % 2 == 1]
    var s = 0
    for e in sq:
        s += e
    assert_equal(s, 165)
    print("rust_concepts: all checks passed")
