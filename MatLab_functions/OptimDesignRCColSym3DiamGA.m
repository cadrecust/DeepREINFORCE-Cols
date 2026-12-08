function [minimumFitness,bestWeight,bestdbc,bestnb3,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
isfeasible]=OptimDesignRCColSym3DiamGA(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,...
loadConditions,pmin,pmax,ws,ucfactors,ConvpltGA,colNo)

ncols=length(Hc);

Es=fy/0.00217;

%% GA algorithmic parameters 

populationSize=80;
numberOfGenes=40;
crossoverProbability=0.6;
mutationProbability=0.05;
tournamentSelectionParameter=0.8;
numberOfGenerations=100;
numberCopies=1;
tournamentSize=2;

%% Construction performance
ucwire=ucfactors(1);
uclinks=ucfactors(2);
ucrebar=ucfactors(3);
quantwire=ucfactors(7);
quantlinks=ucfactors(8);
ucManCutBend=ucfactors(4);
ucLorry=ucfactors(6);
quantLorry=ucfactors(9);
perfManCutBend=ucfactors(10);
ucManTyeAssem=ucfactors(5);
perfManTyeAssem=ucfactors(11);

%% Optimization variables 
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
[sepMinDbmin,~]=sepMinMaxColsHK13(dbmin,20);
dvs=10;
bpxy=b-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
hpxy=h-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(hpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

xmax=[ndiam,ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,1,0,0];

%{
xmax=[ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,0,0];
%}
%{
xmax=[ndiam,nbmaxX,nbmaxY];
xmin=[1,0,0];
%}

variableRange=[xmin',xmax']; % search space
numberVariables=size(variableRange,1);

bestIndividualIndex=1;
%% Optimization process
% Optimization - Initialization of populations
fitness=zeros(populationSize,1);
decodedPopulation=zeros(populationSize,numberVariables);

minimumFitness=inf; %Assumes non-negative fitness values!
population=InitializePopulation(populationSize,numberOfGenes);
distrRebar=cell(populationSize,1);
barDiamList=cell(populationSize,1);
diagram=cell(populationSize,1);
iterHist=[];
isfeasible=false;
for iGeneration=1:numberOfGenerations

    for r=1:populationSize
        chromosome=population(r,:);

        % diameter combination
        x=DecodeChromosome(chromosome,variableRange,numberVariables);
        decodedPopulation(r,:)=x;

        nb1=4;
        db1=rebarAvailable(x(1),2);
        db2=rebarAvailable(x(2),2);
        db3=rebarAvailable(x(3),2);

        ab1=db1^2*pi/4;
        ab2=db2^2*pi/4;
        ab3=db3^2*pi/4;
        nb2=x(4);
        nb3=x(5);

        %{
        db1=rebarAvailable(position(1),2);
        db2=db1;
        db3=db1;
        nb1=4;
        nb2=position(2);
        nb3=position(3);
        %}
        nb=nb1+2*nb2+2*nb3;
        dbc(r,:)=[db1,db2,db3];
        nbc(r,:)=[nb1,nb2,nb3];

        nDiams(r,1) = difDiamSizesLayers(dbc(r,:));
        As(r,1)=4*ab1+2*nb2*ab2+2*nb3*ab3;
        fitness(r)=As(r,1);

        [sepMin(r,1),sepMax(r,1)]=sepMinMaxColsHK13(max(dbc(r,:)),20);

        %% Objective function
        Ws(r,1)=WeightRebarMFColsRecElm(nbc(r,:),dbc(r,:),ws,Hc,fcu,ncols,colNo);

        [distrRebar{r},barDiamList{r},sephor1(r,1),sepver1(r,1)]=...
            distrRebarSym3Cols(b,h,[Ccx,Ccy],nb,nb2,nb3,db1,db2,db3,dvs);

        [tabEff,iloadmax,maxLoadCondition,maxgamma,diagram{r},...
        rotdispositionRebar,rotSection,NeutrAx(r,1)]=multiDiagAxisColRecSym3Diam...
        (b,h,loadConditions,dbc(r,:),80,fy,fcu,Es,4,nb2,nb3,distrRebar{r});
        
        Eff(r,1)=tabEff(iloadmax,5);
        Pr(r,1)=tabEff(iloadmax,3);
        Mr(r,1)=tabEff(iloadmax,4);

        %% Constructability metric
        [CS(r,1),CS1,CS2]=CSRebarSingleColsRec3DSym(dbc(r,:),max(rebarAvailable(:,2)),nb2,nb3,...
            nbmaxX,nbmaxY);

        UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                              ucManCutBend,ucLorry,quantLorry,perfManCutBend*CS1,...
                              ucManTyeAssem,perfManTyeAssem*CS2);
        CostRebar(r,1)=UCost*Ws(r,1); 
    end

    for r=1:populationSize
        if all([fitness(r)<minimumFitness, ...
                b*h*pmin<=As(r,1), ...
                As(r,1)<=b*h*pmax,...
                Eff(r,1)<1, ... 
                sephor1(r,1)>=sepMin(r,1), ...
                sepver1(r,1)>=sepMin(r,1), ... 
                nDiams(r,1)>0])

            bestIndividualIndex=r;
            minimumFitness=fitness(r);
            xBest=decodedPopulation(r,:);
            bestWeight=Ws(r,1);
            bestdbc=dbc(r,:);
            bestnb3=nbc(r,:);
            bestDiagram=diagram{r};
            bestcxy=NeutrAx(r,1);
            bestEff=Eff(r,1);
			bestPr=Pr(r,1);
            bestMr=Mr(r,1);
            bestCS=CS(r,1);
            bestlistDiamRebar=barDiamList{r};
            bestDistrRebar=distrRebar{r};
            sepRebarXY=[sephor1(r,1),sepver1(r,1)];
            bestCostRebar=CostRebar(r,1);

            isfeasible=true;
        end
    end
    iterHist(iGeneration,1)=iGeneration;
    fitnessHist(iGeneration,1)=minimumFitness;

    tempPopulation=population;

    for i=1:2:populationSize
        i1=TournamentSelect(fitness,tournamentSelectionParameter,tournamentSize);
        i2=TournamentSelect(fitness,tournamentSelectionParameter,tournamentSize);
        chromosome1=population(i1,:);
        chromosome2=population(i2,:);
        
        r=rand;
        if(r<crossoverProbability)
            newChromosomePair=Cross(chromosome1,chromosome2);
            tempPopulation(i,:)=newChromosomePair(1,:);
            tempPopulation(i+1,:)=newChromosomePair(2,:);
        else
            tempPopulation(i,:)=chromosome1;
            tempPopulation(i+1,:)=chromosome2;
        end
    end %Loop over population

    for i=1:populationSize
        originalChromosome=tempPopulation(i,:);
        mutatedChromosome=Mutate(originalChromosome,mutationProbability);
        tempPopulation(i,:)=mutatedChromosome;
    end

    bestIndividual=InsertBestIndividual(population,...
        bestIndividualIndex,numberCopies);

    for i=1:numberCopies    
        tempPopulation(i,:)=bestIndividual(i,:);
    end
    %% Update the population
    population=tempPopulation;
end  %Loop over generations

% Optima Convergence Graph

if all([ConvpltGA==1,isfeasible])
    figure(1)
    if colNo==1
        plot(iterHist,...
           fitnessHist,'-o')
        hold on
        legend('Column 1')
        hold on
    else
        plot(iterHist,...
           fitnessHist,'-o','DisplayName',strcat('Column',num2str(colNo)))
        hold on
    end

    xlabel('Iteration')
    ylabel('Rebar weight (mm^2)')
    title({'Optimum convergence of reinforcement - Concrete columns';
            'GA'})
    hold on
end

if isfeasible==0
    minimumFitness=1e10; % rebar volume (mm^3)
    bestWeight=0;
    bestdbc=zeros(1,3);
    bestnb3=zeros(1,3);
    bestDiagram=[];
    bestcxy=0;
    bestEff=0;
    bestMr=0;
    bestCS=0;
	bestPr=0;
    bestlistDiamRebar=[];
    bestDistrRebar=[];
    sepRebarXY=zeros(1,2);
    bestCostRebar=0;
    bestRotSec=[];
    bestRotRebar=[];
end
end
%% Function 

function nDiams = difDiamSizesLayers(vector)
    nitemsVec=length(vector);
    dbsecdif0=[];
    for ii=1:nitemsVec
        dbsecdif0=[dbsecdif0,vector(1,ii)];
    end
    [dbsort,ind]=sort(dbsecdif0);
    ndbdif0=length(dbsort);
    nbj=1; 
    jj=1;
    a=[];
    for ii=1:ndbdif0-1
        if dbsort(ii)~=dbsort(ii+1)
            a=[a,nbj]; 
            nbj=1; 
            jj=jj+1;
        else
            nbj=nbj+1;
        end
    end
    a=[a,nbj];
    nDiams=length(a);
end

function newChromosomePair=Cross(chromosome1,chromosome2)

    nGenes=size(chromosome1,2); %Both chromosomes must have the same length

    crossoverPoint=1+fix(rand*(nGenes-1));

    newChromosomePair=zeros(2,nGenes);
    for j=1:nGenes
        if (j<=crossoverPoint)
            newChromosomePair(1,j)=chromosome1(j);
            newChromosomePair(2,j)=chromosome2(j);
        else
           newChromosomePair(1,j)=chromosome2(j);
           newChromosomePair(2,j)=chromosome1(j); 
        end
    end
end

function x=DecodeChromosome(chromosome,variableRange,numberVariables)

    nGenes=size(chromosome,2);
    k=fix(nGenes/numberVariables);

    x=zeros(1,numberVariables);
    for i=1:numberVariables
        x(1,i)=0.0;
        for j=1:k
            x(1,i)=x(1,i)+chromosome(j+(i-1)*k)*2^(-j);
        end
        x(1,i)=fix(variableRange(i,1)+(variableRange(i,2)-...
               variableRange(i,1))*x(i)/(1-2^(-k)));
    end
end

function population=InitializePopulation(populationSize,nGenes)

    population=zeros(populationSize,nGenes);
    for i=1:populationSize
        for j=1:nGenes
            s=rand;
            if (s<0.5)
                population(i,j)=0;
            else
                population(i,j)=1;
            end
        end
    end
end
function bestIndividual=InsertBestIndividual(population,...
    bestIndividualIndex,numberCopies)

    nGenes=size(population,2);
    bestIndividual=zeros(numberCopies,nGenes);

    for i=1:numberCopies
        bestIndividual(i,:)=population(bestIndividualIndex,:);

    end
end

function mutatedChromosome=Mutate(chromosome,mutationProbability)

    nGenes=size(chromosome,2);
    mutatedChromosome=chromosome;
    for j=1:nGenes
        r=rand;
        if (r<mutationProbability)
            mutatedChromosome(j)=1-chromosome(j);
        end
    end
end

function iSelected=TournamentSelect(fitness,pTournament,tournamentSize)

    populationSize=size(fitness,1);
    iTmp=zeros(tournamentSize);

    r=rand;

    for j=1:tournamentSize
        iTmp(j)=1+fix(rand*populationSize);
    end

    if (r<pTournament)
        maxFitness=fitness(iTmp(1));
        iSelected=iTmp(1);
        for j=1:tournamentSize-1
            
            if (maxFitness<fitness(iTmp(j+1)))
                maxFitness=fitness(iTmp(j+1));
                iSelected=iTmp(j+1);
            end
        end
    
    else
        minFitness=fitness(iTmp(1));
        iSelected=iTmp(1);
        for j=1:tournamentSize-1
            
            if (minFitness>fitness(iTmp(j+1)))
                minFitness=fitness(iTmp(j+1));
                iSelected=iTmp(j+1);
            end
        end

    end
end
