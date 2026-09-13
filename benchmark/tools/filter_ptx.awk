# Strip PTX entry points whose mangled name does not match `pat`.
#
#   awk -v pat='^_Z[0-9]+kernel' -f filter_ptx.awk out.ptx
#
# Everything that is not an entry body (module directives, globals, .func
# definitions) is preserved, so the result is still valid PTX. The `// .globl`
# comment nvcc emits ahead of each entry is dropped along with its entry.

/^\.(visible|weak) \.entry|^\.entry/ {
  name = $NF
  sub(/\(.*/, "", name)
  keep = (name ~ pat)
  in_entry = 1
  if (keep && globl != "") print globl
  globl = ""
}

in_entry {
  if (keep) print
  if ($0 == "}") in_entry = 0
  next
}

/\/\/ \.globl/ { globl = $0; next }

{
  if (globl != "") { print globl; globl = "" }
  print
}

END { if (globl != "") print globl }
