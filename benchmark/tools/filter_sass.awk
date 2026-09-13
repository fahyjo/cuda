# Strip cuobjdump SASS function blocks whose mangled name does not match `pat`.
#
#   cuobjdump --dump-sass out.cubin | awk -v pat='^_Z[0-9]+kernel' -f filter_sass.awk
#
# A block runs from its `Function : <name>` header to the `..........` line that
# closes it; the per-arch preamble ahead of the first block is preserved.

/Function : / {
  name = $NF
  keep = (name ~ pat)
  in_fn = 1
}

in_fn {
  if (keep) print
  if ($0 ~ /^[ \t]*\.\.\.\.\.\.\.\.\.\.[ \t]*$/) in_fn = 0
  next
}

{ print }
