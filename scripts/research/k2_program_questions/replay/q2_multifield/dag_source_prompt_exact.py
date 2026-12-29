# Exact source functions extracted from actual frozen training adapter. Source sha 1ab156216d24b141ed611c6cf220728b732e54f02f9a7bfcff9cc82326b03e06
MARK='Native512x512,'

INSTRUCTION=('Generate exactly the complete output-connected procedural Blender material graph from the source observations. Output only the two-line graph format, no Python, Markdown or reasoning. Line 1 is [N,E,P] (node, link, parameter counts). Line 2 is [type_list, node_records], with N semantic ShaderNode type strings and N matching records. Node 0 is ShaderNodeOutputMaterial; all later nodes have at least one outgoing link to an earlier node. Each record is [outgoing_links,params]. A link is [source_socket_index,earlier_destination_node_index,destination_input_socket_index], strictly sorted by destination node then destination input, each destination input used at most once across the graph. Surface must be bound by an actual Shader closure output. A parameter is [op,attribute_path,value], with op 0 assignment and op 1 supported argument-list call; use actual Blender 4.5 node semantics, valid socket indices, correct physical field constants and parameters. No source images or external files in the graph. Preserve dynamic source fields and actual closure constants, do not invent an absent AO map. ')

def source_prompt(stats,num,extra=''):return [{'role':'user','content':[{'type':'image'} for _ in range(num)]+[{'type':'text','text':INSTRUCTION+stats+extra}]}]

def map_description(maps,overview_count):
 a=[]
 for v in maps:
  prop=v['property']
  conversion='sRGB display of actual linear BaseColor' if prop=='base_color' else ('encoded XYZ as actual numeric 0..1, no color gamma' if prop=='normal' else 'actual numeric 0..1 field display, no color gamma')
  a.append(f'image {overview_count+v["order"]+1}: {prop} ({v["width"]}x{v["height"]} RGB8; {conversion}; AUTHORED_NATIVE_SPATIAL_MAP)')
 return '\nAdditional original-resolution spatial field images follow the unchanged overview images in this exact order: '+ '; '.join(a)+'. Each is an actual source map without resize or overlay. Fields not displayed remain absent or actual constants as described above; do not invent data.'
