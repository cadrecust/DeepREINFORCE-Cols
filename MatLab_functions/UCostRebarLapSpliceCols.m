function UCost=UCostRebarLapSpliceCols(ucwire,quantwire,...
                              ucManCutBend,perfManCutBend)
    
	costWire=ucwire*quantwire;
    costManCutBend=ucManCutBend*perfManCutBend;
    
    UCost=costWire+...
          costManCutBend;        
end