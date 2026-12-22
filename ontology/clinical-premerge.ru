# Remove the clinical layer a previous merge left: the statements about its terms and its studies, and the individual declarations its links put on records outside it, so a re-merge reflects the current clinical sources.
PREFIX tvbc: <https://w3id.org/tvbo/clinical/>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
DELETE { ?o a owl:NamedIndividual }
WHERE  { ?s ?p ?o . ?o a owl:NamedIndividual . FILTER((STRSTARTS(STR(?s), STR(tvbc:)) || EXISTS { ?s a tvbc:ClinicalApplicationStudy }) && !STRSTARTS(STR(?o), STR(tvbc:))) } ;
DELETE { ?s ?p ?o }
WHERE  { ?s ?p ?o . FILTER(STRSTARTS(STR(?s), STR(tvbc:)) || EXISTS { ?s a tvbc:ClinicalApplicationStudy }) }
