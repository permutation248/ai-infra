#!/usr/bin/env python3
"""Extend the smoke-only logging with actual selected/verified token counts."""
import sys
from pathlib import Path
p=Path(sys.argv[1])/'src/runtime/request_manager.cc'
s=p.read_text()
start=s.index('void RequestManager::add_tokens_toward_slo(')
end=s.index('void RequestManager::add_tokens_equal(',start)
block=s[start:end]
assert 'smoke_budget_before_slo' not in block
block=block.replace('  Request &request = all_requests[guid];',
                    '  int const smoke_budget_before_slo = budget;\n  Request &request = all_requests[guid];',1)
block=block.rstrip()
assert block.endswith('}')
block=block[:-1]+'''  if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "slo_selected"},
    {"guid", guid}, {"selected_tokens", smoke_budget_before_slo - budget}}).dump() << std::endl;
}

'''
s=s[:start]+block+s[end:]
needle='''    // Initialize the token tree for the request
    init_token_tree(guid);'''
assert s.count(needle)==1
s=s.replace(needle,'''    if (verbose) std::cout << "[ADASERVE_EVENT] " << json({{"event", "verified_tokens"},
      {"guid", guid}, {"committed_tokens", request.committed_tokens.size()}}).dump() << std::endl;
    // Initialize the token tree for the request
    init_token_tree(guid);''')
p.write_text(s)
print('Added selection and verified-token counts without changing decisions.')
