"""Names a language keeps for itself, and what a declared name that is one of them becomes."""

import keyword

from tvbo.specify.records import _DECLARING_SLOTS, _declared_names


class _ReservedWordsMixin:
    """A printer of a language whose :attr:`reserved_words` cannot be names.

    The code generated around a printed expression declares the names the expression reads as they are written, a parameter of a model or an argument of a function, so a symbol named like a reserved word that the printer writes as a name is refused, naming it, wherever it stands, indexed or not, in a matrix or a sequence; one the printer writes as what it names prints, the axis ``end`` of ``slice_axis(x, end, 0, 2)`` in Julia written as its position (:func:`_afp_axis`). The names a model or a standalone function declares are checked once where its code is generated (:func:`refuse_reserved_names`).
    """

    reserved_language = ""
    """The language the reserved words are of, as a refusal names it."""

    def _print_Symbol(self, expr):
        """*expr* written as its name; one named like a reserved word is refused."""
        if expr.name in self.reserved_words:
            raise ValueError(
                f"{expr.name!r} is a reserved word of {self.reserved_language}, and the code generated around an expression declares the names it reads as they are written; name it otherwise."
            )
        return super()._print_Symbol(expr)

    def _print_IndexedBase(self, expr):
        """The base of an indexed name written as the symbol it labels is, so a reserved word is refused there as anywhere."""
        return self._print(expr.label)

    def _print_Indexed(self, expr):
        """``base[index, ...]``, the base printed (:meth:`_print_IndexedBase`); SymPy's own writes it as it is named."""
        return f"{self._print(expr.base)}[{', '.join(self._print(index) for index in expr.indices)}]"


class _PythonKeywordsMixin(_ReservedWordsMixin):
    """Python's keywords as the reserved words of a printer of Python code; SymPy's own list leaves out ``async`` and ``await``."""

    reserved_language = "Python"
    reserved_words = frozenset(keyword.kwlist)


class _JuliaKeywordsMixin(_ReservedWordsMixin):
    """Julia's reserved words, those its manual lists, as the reserved words of a printer of Julia code; SymPy's Julia printer has none. ``public``, a keyword only at the start of a top-level statement, is a name everywhere an expression stands."""

    reserved_language = "Julia"
    reserved_words = frozenset(
        "baremodule begin break catch const continue do else elseif end export false finally for function global if import let local macro module quote return struct true try using while".split()
    )


class _CKeywordsMixin(_ReservedWordsMixin):
    """C's keywords, and those C++ adds, which CUDA code is compiled as, as the reserved words of a printer of C code; SymPy's C printer writes a symbol named like a keyword under another name than the code around it declares."""

    reserved_language = "C"
    reserved_words = frozenset(
        "alignas alignof and and_eq asm auto bitand bitor bool break case catch char class compl const const_cast constexpr continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast restrict return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq".split()
    )


_RESERVED_WORDS = {mixin.reserved_language.lower(): mixin for mixin in (_PythonKeywordsMixin, _JuliaKeywordsMixin)}
"""The printer of each output language (:func:`tvbo.generate.parts.source_language`) that reserves words and declares every name of a record, by that language. The one C format, the CUDA kernel, writes functions and couplings in place and checks the variables it declares itself."""


def refuse_reserved_names(models, language: str) -> None:
    """Refuse a model, a coupling, an experiment or a function among *models* that declares a name *language* reserves (:data:`_RESERVED_WORDS`), naming the word and the record, by its name or else its label: the code generated from it in that language writes every name it declares as it is written, whether or not an expression reads it. A language that reserves none of them here, the XML of NeuroML and LEMS or YAML, takes every name; the NeuroML adapter is the one generator that writes the names of a model's nested `components`."""
    printer = _RESERVED_WORDS.get(language)
    if printer is not None:
        refuse_declared_names(models, printer.reserved_words, f"a reserved word of {printer.reserved_language}")


def refuse_declared_names(models, taken, meaning: str, slots=_DECLARING_SLOTS) -> None:
    """Refuse a model, a coupling, an experiment or a function among *models* that declares one of the names *taken* in one of its *slots*, naming the name, what it is in the generated code (*meaning*) and the record."""
    for model in models:
        declared = sorted(set(_declared_names(model, slots)) & taken)
        if declared:
            raise ValueError(
                f"{getattr(model, 'name', None) or getattr(model, 'label', None)!r} declares {declared[0]!r}, {meaning}, which the code generated from it would write as a name; name it otherwise."
            )
