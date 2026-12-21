"""Lossless, atom-aware lexical tokenization of SMILES strings.

This module preserves spelling rather than canonicalizing molecules.  It checks
token boundaries and bracket structure; it does not validate molecular valence,
ring closure pairs, or the complete SMILES grammar.  Bracket lowercase symbols
include standard OpenSMILES atoms, RDKit's ``te`` extension, and the ``si`` spelling
observed in UniChem.  Lexical support does not assert chemical validity.
"""

from collections.abc import Iterable


ELEMENTS: tuple[str, ...] = tuple(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I "
    "Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md "
    "No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)

AROMATIC_ATOMS: tuple[str, ...] = ("b", "c", "n", "o", "p", "s", "se", "as", "te", "si")
CHIRAL_PREFIXES: tuple[str, ...] = ("@TH", "@AL", "@SP", "@TB", "@OH")
SINGLE_PUNCTUATION: tuple[str, ...] = (
    ".", "(", ")", "[", "]", "-", "=", "#", "$", ":", "/", "\\", "+", "@", "%", "~", "*"
)

TOKEN_CANDIDATES: tuple[str, ...] = tuple(
    dict.fromkeys(
        ELEMENTS
        + AROMATIC_ATOMS
        + CHIRAL_PREFIXES
        + SINGLE_PUNCTUATION
        + ("@@", "->", "<-")
        + tuple("0123456789")
    )
)

_DIGITS = frozenset("0123456789")
_OUTSIDE_SINGLE_ATOMS = frozenset(("B", "C", "N", "O", "P", "S", "F", "I", "b", "c", "n", "o", "p", "s", "*"))
_OUTSIDE_PUNCTUATION = frozenset(SINGLE_PUNCTUATION) - {"[", "]"}
_BRACKET_ATOMS = frozenset(ELEMENTS + AROMATIC_ATOMS + ("*",))
_BRACKET_SUFFIX_SINGLE = frozenset(("H", "+", "-", ":", "@"))


class TokenizationError(ValueError):
    """A lexical error with a zero-based character position in the input."""

    def __init__(self, message: str, position: int):
        self.position = position
        self.reason = message
        super().__init__(f"{message} at position {position}")


def _unexpected(character: str, position: int) -> TokenizationError:
    if character.isspace():
        return TokenizationError(f"Whitespace is not supported ({character!r})", position)
    if character == "|":
        return TokenizationError("CXSMILES extension text is not supported", position)
    return TokenizationError(f"Unexpected character {character!r}", position)


def _bracket_tokens(smiles: str, opening: int) -> tuple[list[str], int]:
    """Read a bracket atom and return tokens and the next input position."""
    tokens = ["["]
    position = opening + 1
    size = len(smiles)

    while position < size and smiles[position] in _DIGITS:
        tokens.append(smiles[position])
        position += 1

    if position >= size:
        raise TokenizationError("Unclosed bracket atom", opening)
    if smiles[position] == "[":
        raise TokenizationError("Nested bracket atom", position)

    if smiles[position] == "#":
        # RDKit also accepts the atomic-number form, e.g. [#6].
        tokens.append("#")
        position += 1
        digit_start = position
        while position < size and smiles[position] in _DIGITS:
            tokens.append(smiles[position])
            position += 1
        if position == digit_start:
            raise TokenizationError("Expected atomic number after '#'", position)
    else:
        pair = smiles[position : position + 2]
        if len(pair) == 2 and pair in _BRACKET_ATOMS:
            tokens.append(pair)
            position += 2
        elif smiles[position] in _BRACKET_ATOMS:
            tokens.append(smiles[position])
            position += 1
        else:
            if smiles[position].isspace() or smiles[position] == "|":
                raise _unexpected(smiles[position], position)
            raise TokenizationError("Expected a bracket atom symbol", position)

    while position < size:
        character = smiles[position]
        if character == "]":
            tokens.append("]")
            return tokens, position + 1
        if character == "[":
            raise TokenizationError("Nested bracket atom", position)
        if smiles.startswith("@@", position):
            tokens.append("@@")
            position += 2
            continue
        prefix = next((value for value in CHIRAL_PREFIXES if smiles.startswith(value, position)), None)
        if prefix is not None:
            tokens.append(prefix)
            position += len(prefix)
            continue
        if character in _DIGITS or character in _BRACKET_SUFFIX_SINGLE:
            tokens.append(character)
            position += 1
            continue
        raise _unexpected(character, position)

    raise TokenizationError("Unclosed bracket atom", opening)


def tokenize(smiles: str) -> list[str]:
    """Split SMILES into lossless atom and minimal grammar tokens.

    Unrecognized text is reported rather than skipped or mapped to ``[UNK]``.
    ``join(tokenize(smiles)) == smiles`` for every successful call.
    """
    if not isinstance(smiles, str):
        raise TypeError("smiles must be a string")

    tokens: list[str] = []
    position = 0
    while position < len(smiles):
        character = smiles[position]
        if character == "[":
            bracket, position = _bracket_tokens(smiles, position)
            tokens.extend(bracket)
            continue
        if character == "]":
            raise TokenizationError("Closing bracket without an opening bracket", position)

        pair = smiles[position : position + 2]
        if pair in ("Cl", "Br", "@@", "->", "<-"):
            tokens.append(pair)
            position += 2
            continue
        if character in _OUTSIDE_SINGLE_ATOMS or character in _DIGITS or character in _OUTSIDE_PUNCTUATION:
            tokens.append(character)
            position += 1
            continue
        raise _unexpected(character, position)
    return tokens


def detokenize(tokens: Iterable[str]) -> str:
    """Reconstruct the original spelling without inserting separators."""
    return "".join(tokens)
