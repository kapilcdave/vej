# vej

**jev backwards.**

`vej` is an inverse system-1 model. Give it the output probabilities from [`jev`](https://github.com/kapilcdave/jev) and it reconstructs the input JSON that produced them.

## How it works

```
jev:  input JSON  ──▶  probabilities
vej:  probabilities ──▶  input JSON
```

Standard system-1 inference maps a structured input to a distribution over tokens. `vej` runs that mapping in reverse: it treats the probability vector as the observable signal and searches for the most likely JSON object consistent with it.

## Status

This is a bit. It will do numbers on X.

## Usage

```python
from vej import invert

prompt_json = invert(probabilities)
```

## License

MIT
