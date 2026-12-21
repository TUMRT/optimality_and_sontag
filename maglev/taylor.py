"""Low-order Taylor expansion of the rational MagLev drift and input map.

A term maps an exponent tuple to its coefficient. For example, {(2, 0, 1): c}
represents c x₁² x₃. Keeping terms only through the requested total degree
avoids expanding products that the Al'brekht recursion will discard.
"""

import numpy as np


class TaylorJet:
    """Evaluate SymPy arithmetic in truncated multivariate polynomials."""

    def __init__(self, states, degree):
        self.states = tuple(states)
        self.degree = degree
        self.zero = (0,) * len(states)
        self.dtype = np.longdouble
        self._cache = {}

    def constant(self, value):
        value = self.dtype(value)
        return {self.zero: value} if value else {}

    def add(self, a, b):
        result = dict(a)
        for power, value in b.items():
            total = result.get(power, self.dtype(0)) + value
            if total:
                result[power] = total
            else:
                result.pop(power, None)
        return result

    @staticmethod
    def _by_degree(terms):
        groups = {}
        for power, value in terms.items():
            groups.setdefault(sum(power), []).append((power, value))
        return groups

    def multiply(self, a, b):
        result = {}
        groups_a = self._by_degree(a)
        groups_b = self._by_degree(b)
        for da, terms_a in groups_a.items():
            for db, terms_b in groups_b.items():
                if da + db > self.degree:
                    continue
                for alpha, va in terms_a:
                    for beta, vb in terms_b:
                        power = tuple(x + y for x, y in zip(alpha, beta))
                        result[power] = result.get(power, self.dtype(0)) + va * vb
        return {power: value for power, value in result.items() if value}

    def _power(self, base, exponent):
        if exponent.is_Integer and exponent >= 0:
            result = self.constant(1)
            for _ in range(int(exponent)):
                result = self.multiply(result, base)
            return result

        # Binomial expansion of (a + h)^r with h(0) = 0. This handles
        # reciprocals such as 1/D and square roots on the regular branch.
        a = base.get(self.zero, 0)
        if not a:
            raise ValueError("Nonanalytic power at the expansion point")
        h = {power: value for power, value in base.items() if power != self.zero}
        r = self.dtype(str(exponent.evalf(30)))
        coefficient = a**r
        result = self.constant(coefficient)
        h_power = self.constant(1)
        for k in range(1, self.degree + 1):
            h_power = self.multiply(h_power, h)
            if not h_power:
                break
            coefficient = coefficient * (r - k + 1) / (k * a)
            term = {power: value * coefficient for power, value in h_power.items()}
            result = self.add(result, term)
        return result

    def evaluate(self, expression):
        """Return the coefficients, reusing repeated plant subexpressions."""
        if expression not in self._cache:
            self._cache[expression] = self._expand(expression)
        return self._cache[expression]

    def _expand(self, expression):
        if expression.is_Number:
            return self.constant(str(expression.evalf(30)))
        if expression in self.states:
            power = [0] * len(self.states)
            power[self.states.index(expression)] = 1
            return {tuple(power): self.dtype(1)}
        if expression.is_Add:
            result = {}
            for arg in expression.args:
                result = self.add(result, self.evaluate(arg))
            return result
        if expression.is_Mul:
            result = self.constant(1)
            for arg in expression.args:
                result = self.multiply(result, self.evaluate(arg))
            return result
        if expression.is_Pow:
            base, exponent = expression.args
            return self._power(self.evaluate(base), exponent)
        raise ValueError(f"Expected an algebraic plant expression, got {expression.func}")
