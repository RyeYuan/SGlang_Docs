#!/bin/bash
# Shared PD HTTP/bootstrap addresses, checked against SSH config on 2026-11-17.
# Keep the mapping here so serving and router cannot disagree after a node swap.
pd_sz_nodes() {
    cat <<'NODES'
s1 10.41.103.12
s2 10.41.101.10
s3 10.41.101.164
s4 10.41.103.4
s5 10.41.103.19
s6 10.41.103.11
s7 10.41.103.8
s8 10.41.103.13
s9 10.41.103.6
s10 10.41.101.166
NODES
}

pd_sz_node_ip() {
    local name
    name=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    name=${name#sz-}
    pd_sz_nodes | awk -v name="$name" '$1 == name { print $2; found=1 } END { exit !found }'
}

pd_build_no_proxy() {
    local entries item name address result=""
    local -a parts
    entries="${no_proxy:-},${NO_PROXY:-},${PD_NO_PROXY:-},localhost,127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
    # Explicit addresses also support HTTP clients without CIDR NO_PROXY support.
    while read -r name address; do
        entries+=",$address,$name,S${name#s},sz-$name"
    done < <(pd_sz_nodes)
    for item in "$@"; do entries+=",$item"; done
    IFS=',' read -r -a parts <<< "$entries"
    for item in "${parts[@]}"; do
        item=${item//[[:space:]]/}
        [[ -n "$item" ]] || continue
        case ",$result," in
            *,"$item",*) ;;
            *) result+=${result:+,}$item ;;
        esac
    done
    printf '%s\n' "$result"
}
