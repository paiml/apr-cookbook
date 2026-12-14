# check_no_hosted_runners.jq -- workflow JSON rules for the hosted-runner gate (#470).
def hostedre: "^(ubuntu|windows|macos)-";
def exprre: "^\\s*\\$\\{\\{\\s*matrix\\.(?<k>[A-Za-z0-9_-]+)\\s*\\}\\}\\s*$";
def ambiguous: test("^(y|yes|n|no|on|off|true|false|null|~|\\.nan|[-+]?\\.inf|[-+]?[0-9._]+|0[xob][0-9a-f_]+|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}.*|[0-9]+(:[0-9]+)+)$"; "i");
def orempty: if . == null or . == false or . == [] or . == "" or . == 0 then {} else . end;
def leafok: type == "string" and (contains("${{") | not) and (ambiguous | not);
def expand($mx):
  if type != "string" then {u: true, items: []}
  elif (contains("${{") | not) then {u: false, items: [.]}
  elif test(exprre) then
    (capture(exprre).k) as $k | ($mx[$k]) as $v
    | if ($mx | has("include")) then {u: true, items: []}
      elif ($v | type) == "array" and ($v | all(type == "string" or type == "array"))
         and ([$v[] | if type == "array" then .[] else . end] | all(leafok))
      then {u: false, items: [$v[] | if type == "array" then .[] else . end]}
      else {u: true, items: []} end
  else {u: true, items: []} end;
(if length != 1 then error("one YAML document per workflow file") else .[0] end)
| (. | orempty) as $root | (if ($root | type) == "object" then $root else error("not a mapping") end)
| (.jobs | orempty) as $jobs | (if ($jobs | type) == "object" then $jobs else error("jobs not a mapping") end)
| to_entries[] | . as $e | $e.value as $j
| (if ($j | type) != "object" then error("job \($e.key) not a mapping") else . end)
| ($j.strategy | orempty) as $strat
| (if $strat != null and ($strat | type) != "object" then error("strategy not a mapping") else . end)
| (if ($strat.matrix | type) == "object" then $strat.matrix else {} end) as $mx
| ($j["runs-on"]) as $ro
| (if ($ro | type) == "object" then
     {ok: ((($ro | keys) - ["group", "labels"]) | length == 0),
      labels: ((($ro.labels // []) | if type == "array" then . else [.] end)
               + (if ($ro.group | type) == "string" then [$ro.group] else [] end))}
   elif ($ro | type) == "array" then {ok: true, labels: $ro}
   elif ($ro | type) == "string" then {ok: true, labels: [$ro]}
   else {ok: true, labels: []} end) as $s
| ([$s.labels[] | expand($mx)]) as $ex
| if ($s.ok | not) or any($ex[]; .u) or any($ex[].items[]; type == "string" and test(hostedre; "i"))
  then "\($file) \($e.key)" else empty end
